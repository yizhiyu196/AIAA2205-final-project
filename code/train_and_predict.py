"""Reproducible end-to-end training, validation verification, and test inference entrypoint."""

from __future__ import annotations

import ssl_fix  # noqa: F401
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import torch
import torchvision
import transformers
from torch.utils.data import DataLoader

from dataset import RawImageCaptionDataset, collate_raw_batch
from metrics import CorpusTextMetrics, MiniLMSimilarityEvaluator
from model import EnsembleCaptioningSystem, export_final_checkpoint, generate_captions, load_final_checkpoint


@torch.inference_mode()
def run_predict(
    checkpoint_path: Path,
    image_dir: Path,
    output_csv: Path,
    batch_size: int = 64,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    system, decode_kwargs, mbr_metrics = load_final_checkpoint(checkpoint_path, device=device)

    img_size = int(decode_kwargs.get("image_size", 280))
    ds = RawImageCaptionDataset(
        image_dir=image_dir,
        labels_csv=None,
        tokenizer=system.tokenizer,
        image_size=img_size,
        is_train=False,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_raw_batch,
    )

    all_ids, all_preds = [], []
    use_mbr = bool(decode_kwargs.get("use_mbr", False))
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
    for imgs, _, img_ids, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        with amp_ctx:
            preds = generate_captions(
                system,
                imgs,
                beam_size=int(decode_kwargs.get("beam_size", 5)),
                max_len=int(decode_kwargs.get("max_len", 30)),
                min_len=int(decode_kwargs.get("min_len", 4)),
                length_penalty=float(decode_kwargs.get("length_penalty", 0.3)),
                no_repeat_ngram_size=int(decode_kwargs.get("no_repeat_ngram_size", 3)),
                tta_hflip=bool(decode_kwargs.get("tta_hflip", True)),
                mbr_metrics=mbr_metrics if use_mbr else None,
                mbr_temp=float(decode_kwargs.get("mbr_temp", 0.3)),
            )
        all_ids.extend(img_ids)
        all_preds.extend(preds)

    df = pd.DataFrame({"image_id": all_ids, "description": all_preds}).sort_values("image_id")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")

    # Strict schema checks
    assert list(df.columns) == ["image_id", "description"]
    expected_ids = {p.stem for p in image_dir.glob("*.jpg")}
    assert set(df["image_id"]) == expected_ids
    assert len(df) == len(expected_ids)
    assert not df["description"].isna().any()
    assert not df["description"].str.strip().eq("").any()
    for bad_tok in ("<unk>", "<pad>", "<bos>", "<eos>"):
        assert not df["description"].str.contains(bad_tok, regex=False).any()

    print(
        f"Wrote {len(df)} predictions to {output_csv} in {time.time() - t0:.1f}s "
        f"(decode={decode_kwargs})"
    )


@torch.inference_mode()
def run_verify_val(
    checkpoint_path: Path,
    data_root: Path,
    batch_size: int = 64,
    save_csv: Path | None = None,
) -> tuple[float, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system, decode_kwargs, mbr_metrics = load_final_checkpoint(checkpoint_path, device=device)
    img_size = int(decode_kwargs.get("image_size", 280))

    ds = RawImageCaptionDataset(
        image_dir=data_root / "Validation",
        labels_csv=data_root / "Validation_Labels.csv",
        tokenizer=system.tokenizer,
        image_size=img_size,
        is_train=False,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_raw_batch,
    )

    all_ids, all_preds, all_refs = [], [], []
    use_mbr = bool(decode_kwargs.get("use_mbr", False))
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
    for imgs, _, img_ids, refs in loader:
        imgs = imgs.to(device, non_blocking=True)
        with amp_ctx:
            preds = generate_captions(
                system,
                imgs,
                beam_size=int(decode_kwargs.get("beam_size", 5)),
                max_len=int(decode_kwargs.get("max_len", 30)),
                min_len=int(decode_kwargs.get("min_len", 4)),
                length_penalty=float(decode_kwargs.get("length_penalty", 0.3)),
                no_repeat_ngram_size=int(decode_kwargs.get("no_repeat_ngram_size", 3)),
                tta_hflip=bool(decode_kwargs.get("tta_hflip", True)),
                mbr_metrics=mbr_metrics if use_mbr else None,
                mbr_temp=float(decode_kwargs.get("mbr_temp", 0.3)),
            )
        all_ids.extend(img_ids)
        all_preds.extend(preds)
        all_refs.extend(refs)

    ev = MiniLMSimilarityEvaluator(data_root / "Text_Embedding_Model", data_root / "Validation_Labels.csv", device=device)
    val_cos = ev.evaluate_predictions(all_ids, all_preds)
    tr_df = pd.read_csv(data_root / "Training_Labels.csv")
    corp = CorpusTextMetrics(tr_df["description"]).evaluate_corpus(all_preds, all_refs)
    if save_csv is not None:
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"image_id": all_ids, "description": all_preds}).to_csv(save_csv, index=False, encoding="utf-8")
    print(f"Verified Validation MiniLM Cosine Similarity: {val_cos:.6f} | Corpus metrics: {corp}")
    return float(val_cos), corp


def run_full_pipeline(data_root: Path, work_root: Path, test_dir: Path, batch_size: int) -> None:
    missing = [
        path for path in (data_root / "Training", data_root / "Validation", data_root / "Text_Embedding_Model", test_dir)
        if not path.is_dir()
    ]
    missing.extend(
        path for path in (data_root / "Training_Labels.csv", data_root / "Validation_Labels.csv")
        if not path.is_file()
    )
    if missing:
        raise FileNotFoundError("Missing course inputs: " + ", ".join(str(path) for path in missing))

    code_dir = Path(__file__).resolve().parent
    work_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=work_root))
    experiments = run_dir / "experiments"
    print(f"Reproduction outputs: {run_dir}", flush=True)

    def _call(script: str, *cli_args: str) -> None:
        cmd = [
            sys.executable, "-u", str(code_dir / script),
            "--data-root", str(data_root), "--work-dir", str(experiments), *cli_args,
        ]
        print(">>>", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True)

    _call("cache_features.py", "--specs", "dinov2_small_reg:280", "--batch-size", str(batch_size))
    common_stage2 = (
        "--stage", "2", "--backbones", "dinov2_small_reg:280", "--fusion", "single",
        "--decoder-kind", "transformer", "--pos-type", "rope", "--ffn-type", "swiglu",
        "--no-gated-cross-attn", "--tok-kind", "word", "--min-freq", "1", "--use-hflip",
        "--batch-size", "128", "--seed", "42", "--ema-decay", "0.985",
        "--label-smoothing", "0.1", "--eval-every", "2",
    )
    _call(
        "train.py", "--exp-name", "exp06d_dino_small_280_d512_L6", *common_stage2,
        "--d-model", "512", "--n-layers", "6", "--n-heads", "8",
        "--epochs", "20", "--lr", "3e-4", "--weight-decay", "0.05",
        "--dropout", "0.25", "--drop-path", "0.10",
    )
    _call(
        "train.py", "--exp-name", "exp05d_dinov2_small_280", *common_stage2,
        "--d-model", "384", "--n-layers", "4", "--n-heads", "6",
        "--epochs", "22", "--lr", "4e-4", "--weight-decay", "0.04",
        "--dropout", "0.22", "--drop-path", "0.08",
    )
    runs = experiments / "runs"
    common_stage3 = (
        "--stage", "3", "--unfreeze-1", "4", "--grad-accum", "2",
        "--seed", "42", "--ema-decay", "0.99", "--label-smoothing", "0.1",
    )
    _call(
        "train.py", "--exp-name", "exp07b_stage3_dino_small_280_d512_L6", *common_stage3,
        "--resume", str(runs / "exp06d_dino_small_280_d512_L6" / "best.pt"),
        "--raw-image-size", "280", "--epochs", "10", "--batch-size", "32",
        "--lr-backbone", "1.5e-5", "--lr", "6e-5",
    )
    # The published 336px weights retain their 20x20 Stage-2 position table.
    # Use a reconstructed fine-tuning schedule for the missing exp07d run config.
    _call(
        "train.py", "--exp-name", "exp07d_stage3_dino_small_336_d384", *common_stage3,
        "--resume", str(runs / "exp05d_dinov2_small_280" / "best.pt"),
        "--raw-image-size", "336", "--override-backbone-size", "336",
        "--epochs", "8", "--batch-size", "24", "--lr-backbone", "1.2e-5", "--lr", "5e-5",
    )

    branch_names = ("exp07b_stage3_dino_small_280_d512_L6", "exp07d_stage3_dino_small_336_d384")
    branches = [
        load_final_checkpoint(runs / name / "best.pt", device=torch.device("cpu"))[0]
        for name in branch_names
    ]
    if branches[0].tokenizer.to_dict() != branches[1].tokenizer.to_dict():
        raise ValueError("The ensemble branches must have identical token-to-ID mappings")
    ensemble = EnsembleCaptioningSystem(branches, weights=[0.55, 0.45])
    train_descriptions = pd.read_csv(data_root / "Training_Labels.csv")["description"]
    idf_metrics = CorpusTextMetrics(train_descriptions)
    decode_kwargs = {
        "beam_size": 8, "length_penalty": 0.5, "min_len": 4, "max_len": 30,
        "no_repeat_ngram_size": 3, "tta_hflip": True, "use_mbr": True,
        "mbr_temp": 0.3, "image_size": 336,
    }
    checkpoint_path = run_dir / "model" / "final_model.pt"
    size = export_final_checkpoint(
        ensemble,
        checkpoint_path,
        decode_kwargs=decode_kwargs,
        idf_state=idf_metrics.state_dict(),
    )
    branches[0].tokenizer.save(run_dir / "model" / "vocab.json")
    print(f"Exported {checkpoint_path} ({size:,} bytes)", flush=True)

    # Pre-export vs post-export check on first 32 Validation samples & per-branch full Validation evaluation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev = MiniLMSimilarityEvaluator(data_root / "Text_Embedding_Model", data_root / "Validation_Labels.csv", device=device)
    branch_metrics = {}
    for b_name, b_img_sz in zip(branch_names, (280, 336)):
        b_sys, _, _ = load_final_checkpoint(runs / b_name / "best.pt", device=device)
        b_ds = RawImageCaptionDataset(
            data_root / "Validation", data_root / "Validation_Labels.csv", b_sys.tokenizer, image_size=b_img_sz, is_train=False
        )
        b_loader = DataLoader(
            b_ds, batch_size=batch_size, shuffle=False, num_workers=4, persistent_workers=True,
            pin_memory=(device.type == "cuda"), collate_fn=collate_raw_batch,
        )
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
        b_res = {}
        for tag, cfg in (
            ("beam3_lp0.7", {"beam_size": 3, "length_penalty": 0.7, "tta_hflip": False, "mbr_metrics": None}),
            ("final_preset", {"beam_size": 8, "length_penalty": 0.5, "tta_hflip": True, "mbr_metrics": idf_metrics, "mbr_temp": 0.3}),
        ):
            ids_b, preds_b, refs_b = [], [], []
            with torch.inference_mode():
                for imgs, _, iids, refs in b_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    with amp_ctx:
                        p = generate_captions(b_sys, imgs, max_len=30, min_len=4, no_repeat_ngram_size=3, **cfg)
                    ids_b.extend(iids)
                    preds_b.extend(p)
                    refs_b.extend(refs)
            b_res[tag] = {
                "val_minilm_cos": float(ev.evaluate_predictions(ids_b, preds_b)),
                **idf_metrics.evaluate_corpus(preds_b, refs_b),
            }
        branch_metrics[b_name] = b_res
        print(f"Branch [{b_name} @ {b_img_sz}px]: {b_res}", flush=True)
        del b_sys

    # Pre-export vs post-export 64-sample parity check before deleting in-memory ensemble
    ds_check = RawImageCaptionDataset(
        data_root / "Validation", data_root / "Validation_Labels.csv", branches[0].tokenizer, image_size=336, is_train=False
    )
    chk_imgs, _, chk_ids, _ = collate_raw_batch([ds_check[i] for i in range(min(64, len(ds_check)))])
    ens_gpu = ensemble.to(device).eval()
    exp_sys, _, exp_mbr = load_final_checkpoint(checkpoint_path, device=device)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
    with torch.inference_mode(), amp_ctx:
        chk_in = chk_imgs.to(device)
        pre_p = generate_captions(
            ens_gpu, chk_in, beam_size=8, max_len=30, min_len=4, length_penalty=0.5,
            no_repeat_ngram_size=3, tta_hflip=True, mbr_metrics=idf_metrics, mbr_temp=0.3,
        )
        post_p = generate_captions(
            exp_sys, chk_in, beam_size=8, max_len=30, min_len=4, length_penalty=0.5,
            no_repeat_ngram_size=3, tta_hflip=True, mbr_metrics=exp_mbr, mbr_temp=0.3,
        )
    pre_post_exact = sum(a == b for a, b in zip(pre_p, post_p))
    print(f"Pre-export vs post-export parity ({len(chk_ids)} samples): {pre_post_exact}/{len(chk_ids)}", flush=True)
    del ens_gpu, exp_sys, ensemble, branches
    if device.type == "cuda":
        torch.cuda.empty_cache()

    val_csv = run_dir / "validation_predictions.csv"
    val_cos, val_corp = run_verify_val(checkpoint_path, data_root, batch_size=batch_size, save_csv=val_csv)
    test_csv = run_dir / "test_predictions.csv"
    run_predict(checkpoint_path, test_dir, test_csv, batch_size=batch_size)

    test_df = pd.read_csv(test_csv)
    manifest = {
        "env_info": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "precision": "cuda_bfloat16_autocast" if device.type == "cuda" else "cpu_float32",
        },
        "seed": 42,
        "checkpoint_bytes": size,
        "decode_kwargs": decode_kwargs,
        "ensemble_weights": [0.55, 0.45],
        "branch_validation_metrics": branch_metrics,
        "pre_post_export_exact_64": {"matched": pre_post_exact, "total": len(chk_ids)},
        "final_ensemble_validation": {"val_minilm_cos": val_cos, **val_corp},
        "test_csv_summary": {
            "rows": int(len(test_df)),
            "unique_captions": int(test_df["description"].nunique()),
            "mean_words": float(test_df["description"].astype(str).str.split().str.len().mean()),
        },
    }
    (run_dir / "reproduction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["predict", "verify-val", "full"], default="predict")
    parser.add_argument("--data-root", type=Path, default=default_root)
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint for predict or verify-val")
    parser.add_argument("--test-dir", type=Path, help="Test JPEG directory (defaults to Test under --data-root)")
    parser.add_argument("--output", type=Path, help="CSV output for predict or verify-val")
    parser.add_argument("--work-dir", type=Path, default=default_root / "reproduction",
                        help="Parent directory for independent --mode full runs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for feature caching and final inference")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    checkpoint = args.checkpoint or default_root / "model" / "final_model.pt"
    test_dir = args.test_dir or args.data_root / "Test"
    if args.mode == "predict":
        size_b = os.path.getsize(checkpoint)
        print(f"Checkpoint size: {size_b:,} bytes (< 200,000,000: {size_b < 200_000_000})")
        run_predict(checkpoint, test_dir, args.output or default_root / "test_predictions.csv",
                    batch_size=args.batch_size)
    elif args.mode == "verify-val":
        run_verify_val(checkpoint, args.data_root, batch_size=args.batch_size, save_csv=args.output)
    else:
        if args.checkpoint is not None or args.output is not None:
            parser.error("--mode full writes a new checkpoint and CSVs under --work-dir")
        run_full_pipeline(args.data_root.resolve(), args.work_dir.resolve(), test_dir.resolve(), args.batch_size)


if __name__ == "__main__":
    main()
