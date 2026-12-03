import copy
from datetime import datetime
import json
from pathlib import Path
import random
import shutil
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from . import checkpoint
from .common import atomic_write, environment, sha256, source_fingerprint, synchronize, write_json
from .data import PAD, encode_caption, inventory, label_path, labels, vocabulary, write_predictions
from .decoding import cache_batches, generation_stats, infer_batches
from .evaluation import SimilarityEvaluator, csv_predictions
from .model import Captioner, caption_loss_sum, descriptions, generate, make_captioner, shift_caption
from .retrieval import build_bank, cached_keys, candidate_inputs, search, training_exclusions, write_neighbors
from .vision import load_cache, weights_fingerprint


def training_data(root, config, images=None):
    weight_sha = weights_fingerprint(config["backbone"])
    if images is None:
        images = inventory(root, "training")
    references = labels(root, "training", images)
    cache = load_cache(root, "training", images, config, weight_sha)
    vocab = vocabulary(references, config["tokenizer"])
    tokens = [torch.tensor(encode_caption(references[key], vocab), dtype=torch.long) for key in cache.ids]
    return cache, vocab, tokens, weight_sha


def make_optimizer(model, config):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                             lr=config["learning_rate"], weight_decay=config["weight_decay"])


def update(model, optimizer, spatial, captions, device, grad_clip, candidates=None):
    tokens = pad_sequence(captions, batch_first=True, padding_value=PAD)
    inputs, targets = shift_caption(tokens)
    target_count = int(targets.ne(PAD).sum())
    optimizer.zero_grad(set_to_none=True)
    targets = targets.to(device)
    logits, gates = model(spatial.to(device), inputs.to(device), candidates, return_gates=True)
    loss_sum = caption_loss_sum(logits, targets)
    if not torch.isfinite(loss_sum):
        raise FloatingPointError("训练 loss 出现 NaN 或 Inf")
    (loss_sum / target_count).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
    optimizer.step()
    gate_sum = float((gates * targets.ne(PAD)).sum()) if candidates is not None else 0.0
    return float(loss_sum.detach()), target_count, float(norm.detach()), gate_sum


def _rng(device):
    state = {"cpu": torch.get_rng_state(), "device_type": device.type}
    if device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if state["device_type"] == device.type:
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["accelerator"], device)
        elif device.type == "mps":
            torch.mps.set_rng_state(state["accelerator"])


def _publish_run(run, payload):
    progress = payload["progress"]
    history = progress["history"]
    if history and progress["best_epoch"] == progress["epoch"] and payload["metadata"]["validation_score"] is not None:
        for source, target in [(run / "last.pt", run / "best.pt"),
                               (run / f"validation_epoch_{progress['epoch']:03d}.csv", run / "validation_predictions.csv"),
                               (run / f"examples_epoch_{progress['epoch']:03d}.json", run / "qualitative_examples.json")]:
            atomic_write(target, lambda temporary: shutil.copyfile(source, temporary))
    atomic_write(run / "metrics.jsonl", lambda temp: temp.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in history), encoding="utf-8"))
    summary = {"run_id": run.name, "completed_epochs": progress["epoch"], "global_step": progress["global_step"],
               "batches_in_current_epoch": progress["batches_done"], "best_epoch": progress["best_epoch"],
               "best_validation_score": progress["best_score"], "epoch_metrics": history,
               "total_fit_seconds": sum(row["fit_seconds"] for row in history) + progress["fit_seconds"],
               "total_validation_generation_seconds": sum(row["generation_seconds"] for row in history),
               "total_validation_scoring_seconds": sum(row["scoring_seconds"] for row in history),
               "last_checkpoint_bytes": (run / "last.pt").stat().st_size}
    if (run / "best.pt").exists():
        summary["best_checkpoint_bytes"] = (run / "best.pt").stat().st_size
    write_json(run / "summary.json", summary)


def train(root, config, device, run_id, resume=False, max_epochs=None, max_steps=None, batch_size=None):
    if not run_id or run_id in {".", ".."} or not all(c.isascii() and (c.isalnum() or c in "-_") for c in run_id):
        raise ValueError("run ID 只接受 ASCII 字母、数字、连字符或下划线")
    config = copy.deepcopy(config)
    root = Path(root).resolve()
    config["data_root"] = str(root)
    config["cache_dir"] = str(Path(config["cache_dir"]).resolve())
    config["runs_dir"] = str(Path(config["runs_dir"]).resolve())
    settings = config["training"]
    if batch_size is not None:
        settings["batch_size"] = batch_size
    batch_size = settings["batch_size"]
    max_epochs = settings["max_epochs"] if max_epochs is None else max_epochs
    if batch_size < 1 or max_epochs < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("batch size、max epochs 和 max steps 必须为正数")
    run = Path(config["runs_dir"]) / run_id
    last = run / "last.pt"
    if run.exists() and not resume:
        raise ValueError(f"run 已存在 {run}，请使用新 ID 或显式 --resume")
    if resume and not last.is_file():
        raise FileNotFoundError(f"恢复需要 {last}")
    print(f"{'恢复' if resume else '启动'} {run}，数据 {root}，设备 {device}，batch size {batch_size}", flush=True)

    retrieval = config.get("retrieval")
    training_images = inventory(root, "training") if retrieval is not None else None
    train_cache, vocab, tokens, weight_sha = training_data(root, config, training_images)
    validation_images = inventory(root, "validation")
    validation_cache = load_cache(root, "validation", validation_images, config, weight_sha)
    evaluator = SimilarityEvaluator(root, device, validation_images)
    metadata = {"run_id": run_id, "source_sha256": source_fingerprint(), "weights_sha256": weight_sha,
                "cache_fingerprints": {"training": train_cache.fingerprint, "validation": validation_cache.fingerprint},
                "label_fingerprints": {split: sha256(label_path(root, split)) for split in ("training", "validation")}}
    bank = None
    validation_retriever = None
    retrieval_seconds = None
    if retrieval is not None:
        started = perf_counter()
        bank = build_bank(train_cache, tokens, vocab)
        bank_keys = bank["keys"].to(device)
        train_rows = search(bank_keys, bank_keys, retrieval["k"], training_exclusions(training_images)).indices.cpu()
        validation_nearby = search(cached_keys(validation_cache).to(device), bank_keys, retrieval["k"])
        validation_rows = validation_nearby.indices.cpu()
        validation_positions = {key: index for index, key in enumerate(validation_cache.ids)}
        retrieval_seconds = perf_counter() - started
        metadata["retrieval_bank_sha256"] = bank["fingerprint"]
        print(f"Top-{retrieval['k']} 训练与验证候选已准备，耗时 {retrieval_seconds:.2f}s", flush=True)

        def validation_retriever(ids, spatial):
            return candidate_inputs(bank, validation_rows[[validation_positions[key] for key in ids]])

    torch.manual_seed(config["seed"])
    if resume:
        restored = checkpoint.load(last)
        if restored["kind"] != "training" or restored["config"] != config or restored["vocabulary"] != vocab:
            raise ValueError(f"{last} 中的配置或词表不匹配")
        for key in ("cache_fingerprints", "label_fingerprints", "source_sha256", "retrieval_bank_sha256"):
            if restored["metadata"].get(key) != metadata.get(key):
                raise ValueError(f"{last} 中的 {key} 不匹配")
        progress = restored["progress"]
        model = checkpoint.instantiate(restored, device)
        optimizer = make_optimizer(model, settings)
        optimizer.load_state_dict(restored["optimizer_state_dict"])
        _restore_rng(restored["rng"], device)
        _publish_run(run, restored)
        del restored
        print(f"恢复到第 {progress['epoch'] + 1} 轮第 {progress['batches_done']} 个 batch 后，全局步 {progress['global_step']}", flush=True)
    else:
        model = make_captioner(config, len(vocab["id_to_word"]), pretrained=True).to(device)
        optimizer = make_optimizer(model, settings)
        progress = {"epoch": 0, "global_step": 0, "batches_done": 0, "fit_seconds": 0.0, "loss_sum": 0.0,
                    "target_count": 0, "gate_sum": 0.0, "best_score": None, "best_epoch": None, "early_score": None,
                    "bad_epochs": 0, "history": []}
        run.mkdir(parents=True, exist_ok=False)
        import yaml

        atomic_write(run / "config.yaml", lambda tmp: tmp.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8"))
    if bank is not None and not (run / "validation_neighbors.csv").exists():
        write_neighbors(run / "validation_neighbors.csv", validation_cache.ids, bank["image_ids"], validation_nearby)
    metadata.update(checkpoint.parameter_counts(model))
    env = environment(device, run)
    env.update({"resume": resume, "max_epochs": max_epochs, "max_steps": max_steps, "effective_batch_size": batch_size,
                "retrieval_preparation_seconds": retrieval_seconds})
    session_id = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    write_json(run / f"environment_{session_id}.json", env)
    if not resume:
        write_json(run / "environment.json", env)
    sample_ids = sorted(random.Random(config["seed"]).sample(validation_cache.ids, 20))

    def snapshot(validation_score=None):
        payload = {"schema_version": checkpoint.SCHEMA_VERSION, "kind": "training", "config": config,
                   "vocabulary": vocab, "state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                   "metadata": {**metadata, "validation_score": validation_score, "epoch": progress["epoch"],
                                "global_step": progress["global_step"]}, "rng": _rng(device), "progress": progress}
        if bank is not None:
            payload["retrieval_bank"] = bank
        checkpoint.save(last, payload)
        _publish_run(run, payload)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while (progress["epoch"] < max_epochs and progress["bad_epochs"] < settings["patience"]
           and (max_steps is None or progress["global_step"] < max_steps)):
        epoch = progress["epoch"] + 1
        order = torch.randperm(len(tokens), generator=torch.Generator().manual_seed(config["seed"] + epoch)).tolist()
        batches = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
        model.train()
        fit_start = perf_counter()
        for index in range(progress["batches_done"], len(batches)):
            indices = batches[index]
            try:
                candidates = candidate_inputs(bank, train_rows[indices]) if bank is not None else None
                loss, count, norm, gate_sum = update(model, optimizer, train_cache.select(indices),
                                                     [tokens[i] for i in indices], device, settings["grad_clip"], candidates)
            except (RuntimeError, FloatingPointError) as error:
                write_json(run / f"failure_{session_id}.json", {"epoch": epoch, "batch_index": index,
                           "global_step": progress["global_step"], "image_ids": [train_cache.ids[i] for i in indices],
                           "error": str(error), "last_checkpoint": str(last) if last.exists() else None})
                raise
            progress["global_step"] += 1
            progress["batches_done"] = index + 1
            progress["loss_sum"] += loss
            progress["target_count"] += count
            progress["gate_sum"] += gate_sum
            step = progress["global_step"]
            if index == 0 or (index + 1) % settings["log_every_steps"] == 0:
                elapsed = progress["fit_seconds"] + perf_counter() - fit_start
                seen = min((index + 1) * batch_size, len(tokens))
                print(f"epoch {epoch} batch {index + 1}/{len(batches)} step {step} CE {loss/count:.4f} "
                      f"grad {norm:.3f} fit {elapsed:.1f}s throughput {seen / elapsed:.1f} img/s", flush=True)
                if index + 1 == settings["log_every_steps"] and epoch == 1:
                    profile = {"device": str(device), "batch_size": batch_size, "batches": index + 1,
                               "images": seen, "fit_seconds": elapsed, "images_per_second": seen / elapsed,
                               "epoch_fit_estimate_seconds": len(tokens) * elapsed / seen}
                    if device.type == "cuda":
                        profile.update({"cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                                        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
                    write_json(run / "training_profile.json", profile)
                    print(f"首批计时与显存 {json.dumps(profile)}", flush=True)
            interrupted = max_steps is not None and step >= max_steps
            if index + 1 < len(batches) and (interrupted or step % settings["checkpoint_every_steps"] == 0):
                progress["fit_seconds"] += perf_counter() - fit_start
                snapshot()
                if interrupted:
                    print(f"已在全局步 {step} 保存中途状态 {last}", flush=True)
                    return run
                fit_start = perf_counter()

        progress["fit_seconds"] += perf_counter() - fit_start
        started = perf_counter()
        predictions, generated, natural = infer_batches(model, cache_batches(validation_cache, batch_size),
                                                       vocab, config["decoding"], device, validation_retriever)
        synchronize(device)
        generation_seconds = perf_counter() - started
        predictions_path = run / f"validation_epoch_{epoch:03d}.csv"
        write_predictions(predictions_path, predictions)
        started = perf_counter()
        score = evaluator.score(csv_predictions(predictions_path))
        scoring_seconds = perf_counter() - started
        write_json(run / f"examples_epoch_{epoch:03d}.json", [
            {"image_id": key, "prediction": predictions[key], "reference": evaluator.references[key],
             "tokens": generated[key], "natural_eos": natural[key]} for key in sample_ids])
        metrics = {"epoch": epoch, "global_step": progress["global_step"], "training_images": len(tokens),
                   "train_target_tokens": progress["target_count"], "train_ce": progress["loss_sum"] / progress["target_count"],
                   "fit_seconds": progress["fit_seconds"], "generation_seconds": generation_seconds,
                   "scoring_seconds": scoring_seconds, "validation_score": score,
                   "validation_predictions_sha256": sha256(predictions_path), **generation_stats(predictions, generated, natural)}
        if bank is not None:
            metrics["mean_training_gate_per_target"] = progress["gate_sum"] / progress["target_count"]
        progress["history"].append(metrics)
        progress.update({"epoch": epoch, "batches_done": 0, "fit_seconds": 0.0, "loss_sum": 0.0, "target_count": 0, "gate_sum": 0.0})
        if progress["best_score"] is None or score > progress["best_score"]:
            progress.update({"best_score": score, "best_epoch": epoch})
        if progress["early_score"] is None or score - progress["early_score"] >= settings["min_delta"]:
            progress.update({"early_score": score, "bad_epochs": 0})
        else:
            progress["bad_epochs"] += 1
        snapshot(score)
        print(f"epoch {epoch} 完成，训练 CE {metrics['train_ce']:.6f}，验证 {score:.9f}，训练 {metrics['fit_seconds']:.2f}s，"
              f"生成 {generation_seconds:.2f}s，评分 {scoring_seconds:.2f}s", flush=True)
    return run


def overfit(root, config, device, output, num_images=32, steps=500):
    if steps < 1 or num_images < 1:
        raise ValueError("诊断图片数和步数必须为正数")
    start = perf_counter()
    cache, vocab, tokens, _ = training_data(root, config)
    indices = sorted(random.Random(config["seed"]).sample(range(len(tokens)), num_images))
    ids, subset = [cache.ids[i] for i in indices], [tokens[i] for i in indices]
    spatial = cache.select(indices).to(device)
    settings = config["training"]
    torch.manual_seed(config["seed"])
    model = Captioner({**config["model"], "dropout": 0.0}, len(vocab["id_to_word"]), pretrained=True).to(device)
    optimizer = make_optimizer(model, settings)
    history = []
    targets = descriptions([row.tolist()[1:] for row in subset], vocab)
    for step in range(1, steps + 1):
        model.train()
        loss, count, norm, _ = update(model, optimizer, spatial, subset, device, settings["grad_clip"])
        if step == 1 or step % 50 == 0 or step == steps:
            model.eval()
            generated, natural = generate(model, spatial, config["decoding"])
            predicted = descriptions(generated, vocab)
            examples = [{"image_id": key, "generated": text, "reference_tokenized": target, "natural_eos": eos}
                        for key, text, target, eos in zip(ids, predicted, targets, natural)]
            exact = sum(text == target for text, target in zip(predicted, targets))
            history.append({"step": step, "train_ce": loss / count, "gradient_norm": norm, "exact": exact,
                            "unique_generated": len(set(predicted)), "examples": examples, "seconds": perf_counter() - start})
            print(f"overfit step {step} CE {loss/count:.6f}，完全匹配 {exact}/{num_images}", flush=True)
    passed = history[-1]["train_ce"] < history[0]["train_ce"] / 4 and history[-1]["exact"] / num_images >= 0.75
    result = {"passed": passed, "seed": config["seed"], "steps": steps, "device": str(device), "num_images": num_images,
              "cache_fingerprint": cache.fingerprint, "data_root": str(Path(root).resolve()),
              "dropout": 0.0, "history": history, "source_sha256": source_fingerprint(), "seconds": perf_counter() - start}
    write_json(output, result)
    if not passed:
        raise ValueError(f"小样本诊断未通过，详见 {output}")
    return result
