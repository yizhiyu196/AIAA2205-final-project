"""Decoding strategy ablation, ensemble builder, and <200MB final checkpoint exporter."""

from __future__ import annotations

import ssl_fix  # noqa: F401
import argparse
import csv
import os
import time
from pathlib import Path
from typing import List

import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import RawImageCaptionDataset, collate_raw_batch
from metrics import CorpusTextMetrics, MiniLMSimilarityEvaluator
from model import (
    EnsembleCaptioningSystem,
    export_final_checkpoint,
    generate_captions,
    load_final_checkpoint,
)


@torch.inference_mode()
def evaluate_decode_config(
    system,
    val_loader: DataLoader,
    minilm_eval: MiniLMSimilarityEvaluator,
    corpus_eval: CorpusTextMetrics,
    device: torch.device,
    beam_size: int,
    length_penalty: float,
    no_repeat_ngram_size: int,
    tta_hflip: bool,
    use_mbr: bool,
    mbr_temp: float = 0.3,
) -> tuple[float, dict, list[str], list[str], float]:
    t0 = time.time()
    all_ids, all_preds, all_refs = [], [], []
    mbr = corpus_eval if use_mbr else None
    amp_ctx = torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    for imgs, _, img_ids, refs in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        with amp_ctx:
            preds = generate_captions(
                system,
                imgs,
                beam_size=beam_size,
                max_len=30,
                min_len=4,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                tta_hflip=tta_hflip,
                mbr_metrics=mbr,
                mbr_temp=mbr_temp,
            )
        all_ids.extend(img_ids)
        all_preds.extend(preds)
        all_refs.extend(refs)
    elapsed = time.time() - t0
    val_cos = minilm_eval.evaluate_predictions(all_ids, all_preds)
    corp = corpus_eval.evaluate_corpus(all_preds, all_refs)
    return float(val_cos), corp, all_ids, all_preds, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=288)
    parser.add_argument("--export-final", type=str, default="")
    parser.add_argument("--mode", type=str, choices=["search", "eval_single"], default="search")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    minilm_eval = MiniLMSimilarityEvaluator(args.data_root / "Text_Embedding_Model", args.data_root / "Validation_Labels.csv", device=device)
    tr_df = pd.read_csv(args.data_root / "Training_Labels.csv")
    corpus_eval = CorpusTextMetrics(tr_df["description"])

    branches = []
    for ckpt in args.checkpoints:
        sys_m, _, _ = load_final_checkpoint(ckpt, device=device)
        branches.append(sys_m)
    system = branches[0] if len(branches) == 1 else EnsembleCaptioningSystem(branches, weights=args.weights).to(device).eval()

    va_ds = RawImageCaptionDataset(
        args.data_root / "Validation",
        args.data_root / "Validation_Labels.csv",
        tokenizer=system.tokenizer,
        image_size=args.image_size,
        is_train=False,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_raw_batch,
    )

    if args.mode == "search":
        configs = [
            ("greedy", 1, 0.5, 3, False, False),
            ("greedy_tta", 1, 0.5, 3, True, False),
            ("beam3_lp0.3", 3, 0.3, 3, False, False),
            ("beam3_lp0.5", 3, 0.5, 3, False, False),
            ("beam5_lp0.2", 5, 0.2, 3, False, False),
            ("beam5_lp0.3", 5, 0.3, 3, False, False),
            ("beam5_lp0.5", 5, 0.5, 3, False, False),
            ("beam5_lp0.7", 5, 0.7, 3, False, False),
            ("beam5_lp0.3_tta", 5, 0.3, 3, True, False),
            ("beam5_lp0.5_tta", 5, 0.5, 3, True, False),
            ("beam8_lp0.3_tta", 8, 0.3, 3, True, False),
            ("beam8_lp0.5_tta_mbr", 8, 0.5, 3, True, True),
        ]
    else:
        configs = [("beam5_lp0.3_tta", 5, 0.3, 3, True, False)]

    results = []
    best_cfg = None
    best_cos = -1.0
    best_preds = None
    best_ids = None

    for name, bsz, lp, ngr, tta, mbr in configs:
        val_cos, corp, v_ids, v_preds, el = evaluate_decode_config(
            system, va_loader, minilm_eval, corpus_eval, device, bsz, lp, ngr, tta, mbr
        )
        print(
            f"[Decode {name:20s}] val_cos={val_cos:.6f} | CIDEr={corp['cider_d']:.4f} | "
            f"BLEU4={corp['bleu4']:.4f} | ROUGE-L={corp['rouge_l']:.4f} | {el:.1f}s"
        )
        results.append(
            {
                "config": name,
                "beam_size": bsz,
                "length_penalty": lp,
                "no_repeat_ngram_size": ngr,
                "tta_hflip": tta,
                "use_mbr": mbr,
                "val_minilm_cos": val_cos,
                **corp,
                "elapsed_s": el,
            }
        )
        if val_cos > best_cos:
            best_cos = val_cos
            best_cfg = results[-1]
            best_preds = v_preds
            best_ids = v_ids

    out_csv = args.data_root / "experiments" / "decode_search_results.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"\nBest decode config: {best_cfg['config']} -> val_cos={best_cos:.6f}")

    if args.export_final:
        decode_kwargs = {
            "beam_size": best_cfg["beam_size"],
            "max_len": 30,
            "min_len": 4,
            "length_penalty": best_cfg["length_penalty"],
            "no_repeat_ngram_size": best_cfg["no_repeat_ngram_size"],
            "tta_hflip": best_cfg["tta_hflip"],
            "use_mbr": best_cfg["use_mbr"],
            "mbr_temp": 0.3,
            "image_size": args.image_size,
        }
        size_b = export_final_checkpoint(
            system,
            args.export_final,
            decode_kwargs=decode_kwargs,
            use_fp16_weights=True,
            idf_state=corpus_eval.state_dict() if best_cfg["use_mbr"] else None,
        )
        print(f"Exported {args.export_final}: {size_b:,} bytes ({size_b / 1e6:.2f} MB)")
        pd.DataFrame({"image_id": best_ids, "description": best_preds}).to_csv(
            args.data_root / "experiments" / "final_val_predictions.csv", index=False
        )


if __name__ == "__main__":
    main()
