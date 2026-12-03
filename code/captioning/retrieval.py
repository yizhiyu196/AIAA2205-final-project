from collections import defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .common import environment, fingerprint, sha256, synchronize, write_json
from .data import PAD, inventory, labels, write_csv, write_predictions
from .vision import load_cache, weights_fingerprint


@dataclass(frozen=True)
class Neighbors:
    indices: torch.Tensor
    scores: torch.Tensor


@dataclass(frozen=True)
class Candidates:
    tokens: torch.Tensor
    lengths: torch.Tensor


def global_keys(spatial):
    return F.normalize(spatial.mean(dim=1), dim=1)


def cached_keys(cache, batch_size=128):
    return torch.cat([global_keys(cache.select(range(start, min(start + batch_size, len(cache.ids)))))
                      for start in range(0, len(cache.ids), batch_size)])


def training_exclusions(images):
    by_hash = defaultdict(list)
    by_id = {}
    for index, image in enumerate(images):
        if image.image_id in by_id:
            raise ValueError(f"训练检索库 ID 重复 {image.image_id}")
        by_id[image.image_id] = index
        by_hash[image.sha256].append(index)
    return [by_hash[image.sha256] for image in images]


def search(queries, keys, k, exclusions=None):
    """库的行按 ID 升序。稳定排序在余弦相等时保留这一顺序。"""
    if k < 1 or len(keys) < 1:
        raise ValueError("Top-k 和检索库大小必须为正数")
    if exclusions is not None and len(exclusions) != len(queries):
        raise ValueError("每个训练查询必须有对应的排除索引")
    indices, scores = [], []
    with torch.no_grad():
        for start in range(0, len(queries), 128):
            similarities = queries[start:start + 128] @ keys.T
            if exclusions is not None:
                pairs = [(row, column) for row, group in enumerate(exclusions[start:start + 128]) for column in group]
                if pairs:
                    rows, columns = zip(*pairs)
                    similarities[rows, columns] = -torch.inf
            selected = torch.argsort(similarities, dim=1, descending=True, stable=True)[:, :k]
            values = similarities.gather(1, selected)
            selected = selected.masked_fill(~values.isfinite(), -1)
            missing = k - selected.shape[1]
            indices.append(F.pad(selected, (0, missing), value=-1))
            scores.append(F.pad(values, (0, missing), value=-torch.inf))
    return Neighbors(torch.cat(indices), torch.cat(scores))


def bank_fingerprint(bank):
    def tensor_hash(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    return fingerprint({"image_ids": bank["image_ids"], "training_cache": bank["training_cache"],
                        **{name: tensor_hash(bank[name]) for name in ("keys", "tokens", "lengths")}})


def build_bank(cache, tokens, vocab):
    if len(cache.ids) != len(tokens):
        raise ValueError("训练检索特征和描述数不一致")
    lengths = torch.tensor([len(sequence) for sequence in tokens], dtype=torch.long)
    padded = torch.full((len(tokens), vocab["max_caption_tokens"]), PAD, dtype=torch.long)
    for index, sequence in enumerate(tokens):
        padded[index, :len(sequence)] = sequence
    bank = {"image_ids": list(cache.ids), "training_cache": cache.fingerprint,
            "keys": cached_keys(cache), "tokens": padded, "lengths": lengths}
    bank["fingerprint"] = bank_fingerprint(bank)
    return bank


def candidate_inputs(bank, indices):
    # pack_padded_sequence 使用 CPU lengths，候选表也保留在 CPU。
    indices = indices.cpu()
    rows = indices.clamp_min(0)
    valid = indices.ge(0)
    tokens = bank["tokens"][rows].masked_fill(~valid.unsqueeze(-1), PAD)
    lengths = bank["lengths"][rows].masked_fill(~valid, 0)
    return Candidates(tokens, lengths)


def write_neighbors(path, query_ids, bank_ids, neighbors):
    write_csv(path, ["image_id", "rank", "source_image_id", "cosine"], (
        (key, rank, bank_ids[index], f"{score:.9f}")
        for key, indices, scores in zip(query_ids, neighbors.indices.cpu().tolist(), neighbors.scores.cpu().tolist())
        for rank, (index, score) in enumerate(zip(indices, scores), start=1) if index >= 0
    ))


def retrieval_baseline(root, config, device, output, metrics_output=None):
    from .evaluation import SimilarityEvaluator, csv_predictions

    if Path(output).exists():
        raise FileExistsError(f"R0 预测已存在 {output}，请指定新的运行目录")
    start = perf_counter()
    weight_sha = weights_fingerprint(config["backbone"])
    training = inventory(root, "training")
    validation = inventory(root, "validation")
    references = labels(root, "training", training)
    train_cache = load_cache(root, "training", training, config, weight_sha)
    val_cache = load_cache(root, "validation", validation, config, weight_sha)
    retrieval_start = perf_counter()
    keys = cached_keys(train_cache).to(device)
    nearby = search(cached_keys(val_cache).to(device), keys, 1)
    synchronize(device)
    retrieval_seconds = perf_counter() - retrieval_start
    sources = [train_cache.ids[index] for index in nearby.indices[:, 0].cpu().tolist()]
    write_predictions(output, {key: references[source] for key, source in zip(val_cache.ids, sources)})
    source_path = Path(output).with_name(f"{Path(output).stem}_sources.csv")
    write_neighbors(source_path, val_cache.ids, train_cache.ids, nearby)
    scoring_start = perf_counter()
    score = SimilarityEvaluator(root, device, validation).score(csv_predictions(output))
    result = {"method": "retrieval-top1", "score": score, "count": len(sources), "device": str(device),
              "retrieval_seconds": retrieval_seconds, "scoring_with_load_seconds": perf_counter() - scoring_start,
              "seconds": perf_counter() - start, "prediction_sha256": sha256(output), "source_ids_sha256": sha256(source_path),
              "cache_fingerprints": {"training": train_cache.fingerprint, "validation": val_cache.fingerprint},
              "environment": environment(device, Path(output).parent), "config": config}
    write_json(metrics_output or Path(output).with_name("summary.json"), result)
    print(f"R0 完整验证 {len(sources)} 张，分数 {score:.9f}，检索 {retrieval_seconds:.2f}s", flush=True)
    return result
