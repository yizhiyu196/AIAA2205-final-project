"""Reproducible end-to-end training, validation verification, and test inference entrypoint."""

from __future__ import annotations

import ssl_fix  # noqa: F401
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import RawImageCaptionDataset, collate_raw_batch
from metrics import CorpusTextMetrics, MiniLMSimilarityEvaluator
from model import generate_captions, load_final_checkpoint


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
) -> float:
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
    return float(val_cos)


def run_full_pipeline(data_root: Path) -> None:
    code_dir = data_root / "code"
    py = sys.executable

    def _call(script: str, *cli_args: str) -> None:
        cmd = [py, "-u", str(code_dir / script), "--data-root", str(data_root), *cli_args]
        print(">>>", " ".join(cmd))
        subprocess.run(cmd, check=True)

    _call("cache_features.py", "--specs", "dinov2_base_reg:280", "dinov2_small_reg:280")
    _call(
        "train.py",
        "--exp-name", "final_dino_base_s2",
        "--stage", "2",
        "--backbones", "dinov2_base_reg:280",
        "--fusion", "single",
        "--decoder-kind", "transformer",
        "--d-model", "320", "--n-layers", "4", "--n-heads", "5",
        "--pos-type", "rope", "--ffn-type", "swiglu", "--no-gated-cross-attn",
        "--tok-kind", "word", "--min-freq", "1",
        "--epochs", "22", "--lr", "4e-4", "--ema-decay", "0.985",
        "--dropout", "0.22", "--drop-path", "0.08", "--weight-decay", "0.04",
    )
    _call(
        "train.py",
        "--exp-name", "final_dino_base_s3",
        "--stage", "3",
        "--resume", str(data_root / "experiments" / "runs" / "final_dino_base_s2" / "best.pt"),
        "--raw-image-size", "280", "--unfreeze-1", "3",
        "--epochs", "10", "--batch-size", "32", "--grad-accum", "2",
        "--lr-backbone", "1.2e-5", "--lr", "5e-5", "--ema-decay", "0.99", "--label-smoothing", "0.1",
    )
    run_predict(
        data_root / "model" / "final_model.pt",
        data_root / "Test",
        data_root / "test_predictions.csv",
    )


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["predict", "verify-val", "full"], default="predict")
    parser.add_argument("--data-root", type=Path, default=default_root)
    parser.add_argument("--checkpoint", type=Path, default=default_root / "model" / "final_model.pt")
    parser.add_argument("--test-dir", type=Path, default=default_root / "Test")
    parser.add_argument("--output", type=Path, default=default_root / "test_predictions.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.mode == "predict":
        size_b = os.path.getsize(args.checkpoint)
        print(f"Checkpoint size: {size_b:,} bytes (< 200,000,000: {size_b < 200_000_000})")
        run_predict(args.checkpoint, args.test_dir, args.output, batch_size=args.batch_size)
    elif args.mode == "verify-val":
        save_p = args.output if str(args.output) != str(default_root / "test_predictions.csv") else None
        run_verify_val(args.checkpoint, args.data_root, batch_size=args.batch_size, save_csv=save_p)
    else:
        run_full_pipeline(args.data_root)


if __name__ == "__main__":
    main()
