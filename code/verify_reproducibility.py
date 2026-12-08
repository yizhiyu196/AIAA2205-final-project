"""Comprehensive offline validation, precision/device, and export parity audit."""

from __future__ import annotations

import ssl_fix  # noqa: F401
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
import transformers
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from dataset import RawImageCaptionDataset, collate_raw_batch
from metrics import CorpusTextMetrics, MiniLMSimilarityEvaluator
from model import EnsembleCaptioningSystem, generate_captions, load_final_checkpoint


def score_csv_official_notebook(
    labels_csv: Path,
    preds_csv: Path,
    model_dir: Path,
    device: torch.device,
) -> float:
    """Exact replica of Computing_Text_Similarity.ipynb scoring logic."""
    labels = pd.read_csv(labels_csv)
    predictions = pd.read_csv(preds_csv)
    labels = labels.assign(image_id=labels["image_filename"].map(lambda v: Path(v).stem))
    merged = labels[["image_id", "description"]].rename(
        columns={"description": "reference_description"}
    ).merge(
        predictions.rename(columns={"description": "predicted_description"}),
        on="image_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(labels) or len(merged) != len(predictions):
        raise ValueError(f"Mismatch in {preds_csv}: {len(merged)} vs {len(labels)}/{len(predictions)}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    emb_model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)

    @torch.inference_mode()
    def encode_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            tokens = {k: v.to(device) for k, v in tokens.items()}
            hidden = emb_model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            batches.append(F.normalize(pooled.float(), p=2, dim=1).cpu())
        return torch.cat(batches).numpy()

    ref_embs = encode_texts(merged["reference_description"].tolist())
    pred_embs = encode_texts(merged["predicted_description"].tolist())
    return float(np.sum(ref_embs * pred_embs, axis=1).mean())


@torch.inference_mode()
def run_cached_inference(
    system,
    cached_batches: list[tuple[torch.Tensor, list[str], list[str]]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    decode_kwargs: dict,
    mbr_metrics: CorpusTextMetrics | None,
) -> tuple[list[str], list[str], list[str], float]:
    t0 = time.time()
    all_ids, all_preds, all_refs = [], [], []
    use_mbr = mbr_metrics is not None
    ctx = (
        torch.amp.autocast(device.type, dtype=amp_dtype)
        if (device.type == "cuda" and amp_dtype is not None)
        else torch.no_grad()
    )
    for imgs, iids, refs in cached_batches:
        imgs_dev = imgs.to(device, non_blocking=True)
        with ctx:
            preds = generate_captions(
                system,
                imgs_dev,
                beam_size=int(decode_kwargs["beam_size"]),
                max_len=int(decode_kwargs.get("max_len", 30)),
                min_len=int(decode_kwargs.get("min_len", 4)),
                length_penalty=float(decode_kwargs["length_penalty"]),
                no_repeat_ngram_size=int(decode_kwargs.get("no_repeat_ngram_size", 3)),
                tta_hflip=bool(decode_kwargs.get("tta_hflip", False)),
                mbr_metrics=mbr_metrics if use_mbr else None,
                mbr_temp=float(decode_kwargs.get("mbr_temp", 0.3)),
            )
        all_ids.extend(iids)
        all_preds.extend(preds)
        all_refs.extend(refs)
    return all_ids, all_preds, all_refs, time.time() - t0


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=default_root)
    parser.add_argument("--checkpoint", type=Path, default=default_root / "model" / "final_model.pt")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-subset", type=int, default=200)
    args = parser.parse_args()

    root = args.data_root.resolve()
    checkpoint_path = args.checkpoint.resolve()
    cuda_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_dev = torch.device("cpu")

    ev_cuda = MiniLMSimilarityEvaluator(root / "Text_Embedding_Model", root / "Validation_Labels.csv", device=cuda_dev)
    tr_df = pd.read_csv(root / "Training_Labels.csv")
    va_df = pd.read_csv(root / "Validation_Labels.csv")
    va_df["image_id"] = va_df["image_filename"].map(lambda x: Path(x).stem)
    corp_eval = CorpusTextMetrics(tr_df["description"])

    report: dict = {
        "env_info": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "transformers": transformers.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "csv_rescoring": {},
        "historical_branches_raw_eval": {},
        "final_model_precision_device_eval": {},
    }

    # 1. CSV Re-scoring
    csv_targets = {
        "example_csv": root / "Validation_Predictions_Example.csv",
        "historical_final_val": root / "experiments" / "final_val_predictions.csv",
        "historical_exp07b_val": root / "experiments" / "runs" / "exp07b_stage3_dino_small_280_d512_L6" / "val_predictions.csv",
        "historical_exp07d_val": root / "experiments" / "runs" / "exp07d_stage3_dino_small_336_d384" / "val_predictions.csv",
        "historical_exp07a_val": root / "experiments" / "runs" / "exp07a_stage3_dino_base_280_d320" / "val_predictions.csv",
        "historical_exp08a_val": root / "experiments" / "runs" / "exp08a_scst_dino_base" / "val_predictions.csv",
        "retrained_full_val": root / "experiments" / "reproduction_full_seed42" / "validation_predictions.csv",
    }
    for name, path in csv_targets.items():
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        m = va_df.merge(df, on="image_id", suffixes=("_ref", "_pred"))
        cos_cuda = score_csv_official_notebook(root / "Validation_Labels.csv", path, root / "Text_Embedding_Model", cuda_dev)
        cos_cpu = score_csv_official_notebook(root / "Validation_Labels.csv", path, root / "Text_Embedding_Model", cpu_dev)
        corp = corp_eval.evaluate_corpus(m["description_pred"].tolist(), m["description_ref"].tolist())
        report["csv_rescoring"][name] = {
            "path": str(path.relative_to(root)),
            "rows": len(df),
            "minilm_cos_cuda": cos_cuda,
            "minilm_cos_cpu": cos_cpu,
            **corp,
        }
        print(f"[CSV Rescore] {name:24s} | cos_cuda={cos_cuda:.8f} | cos_cpu={cos_cpu:.8f} | CIDEr={corp['cider_d']:.4f}", flush=True)

    # Preload validation images at 280x280 and 336x336 into CPU memory
    sys_f, dk_f, mbr_f = load_final_checkpoint(checkpoint_path, device=cuda_dev)
    ds280 = RawImageCaptionDataset(root / "Validation", root / "Validation_Labels.csv", sys_f.tokenizer, image_size=280, is_train=False)
    ds336 = RawImageCaptionDataset(root / "Validation", root / "Validation_Labels.csv", sys_f.tokenizer, image_size=336, is_train=False)
    batches280 = [(imgs, iids, refs) for imgs, _, iids, refs in DataLoader(ds280, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_raw_batch)]
    batches336 = [(imgs, iids, refs) for imgs, _, iids, refs in DataLoader(ds336, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_raw_batch)]
    print(f"Preloaded 280px and 336px Validation images ({len(ds336)} samples).", flush=True)

    # 2. Optional Historical Branches & Zero-Shot 336px Raw-Image Evaluation (if experiments/ checkpoints exist)
    b1_path = root / "experiments" / "runs" / "exp07b_stage3_dino_small_280_d512_L6" / "best.pt"
    b2_path = root / "experiments" / "runs" / "exp07d_stage3_dino_small_336_d384" / "best.pt"
    s5d_path = root / "experiments" / "runs" / "exp05d_dinov2_small_280" / "best.pt"

    if s5d_path.is_file():
        s5d, _, _ = load_final_checkpoint(s5d_path, device=cuda_dev)
        s5d = s5d.float()
        s5d.encoder.image_size = 336
        s5d.encoder.grid_hw = (24, 24)
        ids_zs, preds_zs, refs_zs, el_zs = run_cached_inference(
            s5d, batches336, cuda_dev, torch.bfloat16,
            {"beam_size": 3, "length_penalty": 0.7, "tta_hflip": False, "no_repeat_ngram_size": 3, "min_len": 4, "max_len": 30},
            None,
        )
        report["historical_branches_raw_eval"]["exp05d_zeroshot_336_beam3"] = {
            "val_minilm_cos": float(ev_cuda.evaluate_predictions(ids_zs, preds_zs)),
            **corp_eval.evaluate_corpus(preds_zs, refs_zs),
            "elapsed_s": el_zs,
        }
        print(f"[Raw Eval] exp05d_zeroshot_336_beam3: {report['historical_branches_raw_eval']['exp05d_zeroshot_336_beam3']}", flush=True)
        del s5d

    df_pre = None
    if b1_path.is_file() and b2_path.is_file():
        b1, _, _ = load_final_checkpoint(b1_path, device=cuda_dev)
        b2, _, _ = load_final_checkpoint(b2_path, device=cuda_dev)
        for b_label, b_sys, b_batches in [("exp07b_280", b1, batches280), ("exp07d_336", b2, batches336)]:
            b_res = {}
            for cfg_name, cfg, use_m in [
                ("beam3_lp0.7", {"beam_size": 3, "length_penalty": 0.7, "tta_hflip": False}, None),
                ("beam5_tta_lp0.7", {"beam_size": 5, "length_penalty": 0.7, "tta_hflip": True}, None),
                ("final_preset", {"beam_size": 8, "length_penalty": 0.5, "tta_hflip": True, "mbr_temp": 0.3}, corp_eval),
            ]:
                ids_b, preds_b, refs_b, el_b = run_cached_inference(
                    b_sys, b_batches, cuda_dev, torch.bfloat16, cfg, use_m
                )
                b_res[cfg_name] = {
                    "val_minilm_cos": float(ev_cuda.evaluate_predictions(ids_b, preds_b)),
                    **corp_eval.evaluate_corpus(preds_b, refs_b),
                    "elapsed_s": el_b,
                }
                print(f"[Raw Eval] {b_label} [{cfg_name}]: cos={b_res[cfg_name]['val_minilm_cos']:.6f}, CIDEr={b_res[cfg_name]['cider_d']:.4f}", flush=True)
            report["historical_branches_raw_eval"][b_label] = b_res

        ens_pre = EnsembleCaptioningSystem([b1, b2], weights=[0.55, 0.45]).to(cuda_dev).eval()
        ids_pre, preds_pre, refs_pre, el_pre = run_cached_inference(ens_pre, batches336, cuda_dev, torch.bfloat16, dk_f, corp_eval)
        del ens_pre, b1, b2
        torch.cuda.empty_cache()

        df_pre = pd.DataFrame({"image_id": ids_pre, "description": preds_pre})
        report["historical_branches_raw_eval"]["pre_export_ensemble_cuda_bf16"] = {
            "val_minilm_cos": float(ev_cuda.evaluate_predictions(ids_pre, preds_pre)),
            **corp_eval.evaluate_corpus(preds_pre, refs_pre),
            "elapsed_s": el_pre,
        }

    hist_val_path = root / "experiments" / "final_val_predictions.csv"
    hist_val_df = pd.read_csv(hist_val_path) if hist_val_path.is_file() else None
    retrained_val_path = root / "experiments" / "reproduction_full_seed42" / "validation_predictions.csv"
    retrained_val_df = pd.read_csv(retrained_val_path) if retrained_val_path.is_file() else None

    # 3. Final model precision sweep on full 2,500 Validation images
    preds_by_mode: dict[str, pd.DataFrame] = {}
    for mode_name, amp_dtype in [("cuda_bf16", torch.bfloat16), ("cuda_fp16", torch.float16), ("cuda_fp32", None)]:
        ids_m, preds_m, refs_m, el_m = run_cached_inference(sys_f, batches336, cuda_dev, amp_dtype, dk_f, mbr_f)
        df_m = pd.DataFrame({"image_id": ids_m, "description": preds_m})
        preds_by_mode[mode_name] = df_m
        cos_m = float(ev_cuda.evaluate_predictions(ids_m, preds_m))
        corp_m = corp_eval.evaluate_corpus(preds_m, refs_m)
        entry = {
            "val_minilm_cos": cos_m,
            **corp_m,
            "elapsed_s": el_m,
            "total": len(df_m),
        }
        if hist_val_df is not None:
            m_hist = hist_val_df.merge(df_m, on="image_id", suffixes=("_hist", "_new"))
            entry["exact_matches_vs_historical_val_csv"] = int((m_hist["description_hist"] == m_hist["description_new"]).sum())
        if mode_name == "cuda_bf16":
            if df_pre is not None:
                m_pre = df_pre.merge(df_m, on="image_id", suffixes=("_pre", "_post"))
                entry["exact_matches_pre_vs_post_export"] = int((m_pre["description_pre"] == m_pre["description_post"]).sum())
            out_verified = default_root / "reproduction" / "verified_val_predictions_cuda_bf16.csv"
            out_verified.parent.mkdir(parents=True, exist_ok=True)
            df_m.to_csv(out_verified, index=False, encoding="utf-8")
            if retrained_val_df is not None:
                m_ret = retrained_val_df.merge(df_m, on="image_id", suffixes=("_ret", "_hist"))
                entry["exact_matches_retrained_vs_historical"] = int((m_ret["description_ret"] == m_ret["description_hist"]).sum())
        report["final_model_precision_device_eval"][mode_name] = entry
        hist_str = f"{entry['exact_matches_vs_historical_val_csv']}/2500" if "exact_matches_vs_historical_val_csv" in entry else "N/A"
        print(f"[Final Eval] {mode_name:10s} | cos={cos_m:.8f} | CIDEr={corp_m['cider_d']:.4f} | vs_hist={hist_str} | {el_m:.1f}s", flush=True)

    # Cross-precision comparison against cuda_bf16
    bf16_df = preds_by_mode["cuda_bf16"]
    for other in ("cuda_fp16", "cuda_fp32"):
        m_o = bf16_df.merge(preds_by_mode[other], on="image_id", suffixes=("_bf16", "_other"))
        diffs = m_o[m_o["description_bf16"] != m_o["description_other"]]
        report["final_model_precision_device_eval"][f"cuda_bf16_vs_{other}"] = {
            "exact_matches": int(len(m_o) - len(diffs)),
            "diff_count": int(len(diffs)),
            "total": int(len(m_o)),
            "sample_diffs": diffs.head(5).to_dict(orient="records"),
        }

    # 4. CPU float32 subset comparison (first N Validation images)
    sub_n = min(args.cpu_subset, len(ds336))
    sub_imgs, _, sub_ids, sub_refs = collate_raw_batch([ds336[i] for i in range(sub_n)])
    sub_batches = [(sub_imgs[i : i + args.batch_size], sub_ids[i : i + args.batch_size], sub_refs[i : i + args.batch_size]) for i in range(0, sub_n, args.batch_size)]
    sys_cpu, dk_cpu, mbr_cpu = load_final_checkpoint(checkpoint_path, device=cpu_dev)
    ids_cpu, preds_cpu, _, el_cpu = run_cached_inference(sys_cpu, sub_batches, cpu_dev, None, dk_cpu, mbr_cpu)
    df_cpu = pd.DataFrame({"image_id": ids_cpu, "description": preds_cpu})
    m_cpu_bf16 = df_cpu.merge(bf16_df, on="image_id", suffixes=("_cpu", "_bf16"))
    m_cpu_fp32 = df_cpu.merge(preds_by_mode["cuda_fp32"], on="image_id", suffixes=("_cpu", "_cuda_fp32"))
    report["final_model_precision_device_eval"][f"cpu_fp32_subset_{sub_n}"] = {
        "subset_size": sub_n,
        "elapsed_s": el_cpu,
        "exact_matches_vs_cuda_bf16": int((m_cpu_bf16["description_cpu"] == m_cpu_bf16["description_bf16"]).sum()),
        "exact_matches_vs_cuda_fp32": int((m_cpu_fp32["description_cpu"] == m_cpu_fp32["description_cuda_fp32"]).sum()),
        "sample_diffs_vs_cuda_bf16": m_cpu_bf16[m_cpu_bf16["description_cpu"] != m_cpu_bf16["description_bf16"]].head(5).to_dict(orient="records"),
    }
    print(f"[CPU Subset {sub_n}] matches vs cuda_bf16={report['final_model_precision_device_eval'][f'cpu_fp32_subset_{sub_n}']['exact_matches_vs_cuda_bf16']}/{sub_n}, vs cuda_fp32={report['final_model_precision_device_eval'][f'cpu_fp32_subset_{sub_n}']['exact_matches_vs_cuda_fp32']}/{sub_n}", flush=True)

    default_out_json = (
        default_root / "experiments" / "verification_report.json"
        if (default_root / "experiments").is_dir()
        else default_root / "reproduction" / "verification_report.json"
    )
    out_json = (args.output_json or default_out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved verification report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
