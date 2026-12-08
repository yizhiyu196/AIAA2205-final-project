"""Generates vector PDF figures and exact analysis statistics for the CVPR 2027 report."""

from __future__ import annotations

import ssl_fix  # noqa: F401
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image

from metrics import MiniLMSimilarityEvaluator

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)


def draw_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.55, 2.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3f8", ec="#2b4c7e", lw=0.9, fs=5.8, bold=False):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#1a1a1a"
        )

    def arrow(x1, y1, x2, y2, color="#333333"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.45", lw=0.9, color=color)
        )

    # Top row: Input + TTA
    box(22, 50.5, 56, 9.5, "Input Image + H-Flip TTA  (x, flip(x))", fc="#f7f7f7", ec="#555555", bold=True)

    # Left & Right Branches
    box(3, 31.5, 44, 13.5, "Branch 1: DINOv2-S @ 280\n(20x20 patches + 5 global)\nTop 4 ViT blocks tuned", fc="#dce9f9", ec="#1f5a99")
    box(53, 31.5, 44, 13.5, "Branch 2: DINOv2-S @ 336\n(24x24 patches + 5 global)\nTop 4 ViT blocks tuned", fc="#dce9f9", ec="#1f5a99")

    box(3, 15.5, 44, 12.0, "Spatial Bridge + Decoder B1\n6L SwiGLU-RoPE (d=512)\nUn-gated Cross-Attn", fc="#fff2dd", ec="#b36b00")
    box(53, 15.5, 44, 12.0, "Spatial Bridge + Decoder B2\n4L SwiGLU-RoPE (d=384)\nUn-gated Cross-Attn", fc="#fff2dd", ec="#b36b00")

    # Bottom row: Ensemble & Decoding
    box(8, 1.5, 84, 10.0, "Ensemble (0.55 p_B1 + 0.45 p_B2, TTA Avg)\nBeam (B=8, lp=0.5) + MBR Rerank (Train IDF)  |  167.98 MB", fc="#f3e8f9", ec="#6a329f", bold=True)

    arrow(35, 50.0, 25, 45.5)
    arrow(65, 50.0, 75, 45.5)
    arrow(25, 31.0, 25, 28.0)
    arrow(75, 31.0, 75, 28.0)
    arrow(25, 15.0, 38, 12.0)
    arrow(75, 15.0, 62, 12.0)

    fig.savefig(out_path)
    plt.close(fig)


def draw_progression_and_curves(root: Path, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.05), gridspec_kw={"width_ratios": [1.15, 1.0]})

    milestones = [
        ("Example CSV", 0.512660, "#8c8c8c"),
        ("ResNet50 + LSTM", 0.570104, "#6baed6"),
        ("ResNet50 + TF", 0.579433, "#6baed6"),
        ("ConvNeXt-288 + TF", 0.608337, "#4292c6"),
        ("SwinV2-256 + TF", 0.609970, "#4292c6"),
        ("DINOv2-S@280 (S2)", 0.689601, "#2171b5"),
        ("DINOv2-B@280 (S2)", 0.697591, "#08519c"),
        ("DINOv2-B@280 (S3)", 0.705205, "#238b45"),
        ("Final Ens (S3+MBR)", 0.709080, "#d94801"),
    ]
    labels = [m[0] for m in milestones]
    vals = [m[1] for m in milestones]
    colors = [m[2] for m in milestones]

    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, color=colors, height=0.68, edgecolor="#222222", linewidth=0.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.45, 0.768)
    ax1.set_xlabel("Validation MiniLM Cosine Similarity")
    ax1.set_title("(a) Iterative Progression Across Milestones")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, v in zip(bars, vals):
        ax1.text(v + 0.0025, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=6.8)

    # Panel (b): Training curves from history.json
    curves = [
        ("exp01_resnet50_lstm", "ResNet50 + LSTM", "#7f7f7f", "--", "val_minilm_cos"),
        ("exp04d_convnext224_swiglu_rope_nogate", "ConvNeXt@224 + TF", "#2ca02c", "-.", "val_minilm_cos"),
        ("exp05d_dinov2_small_280", "DINOv2-S@280 (S2)", "#1f77b4", "-", "val_minilm_cos"),
        ("exp05e_dinov2_base_280_d320", "DINOv2-B@280 (S2)", "#9467bd", "-", "val_minilm_cos"),
        ("exp07a_stage3_dino_base_280_d320", "DINOv2-B@280 (S3)", "#d62728", "-", "val_minilm_cos_beam3"),
    ]
    for run_name, lbl, col, ls, key in curves:
        hist = json.loads((root / "experiments" / "runs" / run_name / "history.json").read_text())
        xs = [h["epoch"] for h in hist if key in h]
        ys = [h[key] for h in hist if key in h]
        if run_name.startswith("exp07a"):
            xs = [20 + e for e in xs]
        ax2.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=1.5, marker="o", markersize=2.5)

    ax2.set_xlabel("Epoch (Stage 3 plotted after Ep 20)")
    ax2.set_ylabel("Validation MiniLM Cosine")
    ax2.set_title("(b) Stage-2 & Stage-3 Validation Trajectories")
    ax2.set_ylim(0.32, 0.72)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def draw_diagnostics(root: Path, ev: MiniLMSimilarityEvaluator, out_path: Path) -> dict:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 1.98))

    run_files = [
        ("ResNet50+LSTM (0.568)", root / "experiments/runs/exp01_resnet50_lstm/val_predictions.csv", "#7f7f7f"),
        ("ConvNeXt+TF (0.598)", root / "experiments/runs/exp04d_convnext224_swiglu_rope_nogate/val_predictions.csv", "#2ca02c"),
        ("Final Ensemble (0.709)", root / "experiments/final_val_predictions.csv", "#d94801"),
    ]
    bins = np.linspace(-0.05, 1.0, 26)
    per_image_map = {}
    merged_final = None
    for lbl, path, col in run_files:
        df = pd.read_csv(path)
        mean_c, per_c, merged = ev.evaluate_predictions(df["image_id"], df["description"], return_per_image=True)
        per_image_map[lbl] = per_c
        if "Final" in lbl:
            merged_final = merged.copy()
            merged_final["final_cos"] = per_c
        else:
            merged_final_tmp = merged
        ax1.hist(per_c, bins=bins, density=True, histtype="step", linewidth=1.6, color=col, label=f"{lbl} | med={np.median(per_c):.3f}")
        ax1.axvline(mean_c, color=col, linestyle=":", linewidth=1.1)

    ax1.set_xlabel("Per-Image MiniLM Cosine Similarity")
    ax1.set_ylabel("Density")
    ax1.set_title("(a) Validation Similarity Distribution Shift")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel (b): Decoding ablation on Final Ensemble vs Single Stage-3 Base
    ens_dec = pd.read_csv(root / "experiments/decode_search_ensemble_small_280_336.csv")
    base_dec = pd.read_csv(root / "experiments/decode_search_exp07a.csv")
    sel_cfgs = [
        ("greedy", "Greedy"),
        ("greedy_tta", "Greedy\n+TTA"),
        ("beam3_lp0.3", "Beam3"),
        ("beam5_lp0.5", "Beam5"),
        ("beam5_lp0.5_tta", "Beam5\n+TTA"),
        ("beam8_lp0.5_tta_mbr", "Beam8+TTA\n+MBR"),
    ]
    x = np.arange(len(sel_cfgs))
    y_base = [float(base_dec.loc[base_dec["config"] == k, "val_minilm_cos"].iloc[0]) for k, _ in sel_cfgs]
    y_ens = [float(ens_dec.loc[ens_dec["config"] == k, "val_minilm_cos"].iloc[0]) for k, _ in sel_cfgs]

    ax2.plot(x, y_base, marker="s", linewidth=1.6, color="#08519c", label="Stage-3 DINOv2-B@280")
    ax2.plot(x, y_ens, marker="o", linewidth=1.8, color="#d94801", label="Final Multi-Res Ens")
    for xi, yi in zip(x, y_ens):
        ax2.text(xi, yi + 0.0007, f"{yi:.4f}", ha="center", va="bottom", fontsize=6.4, color="#a63603")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in sel_cfgs], fontsize=6.8)
    ax2.set_ylim(0.697, 0.7115)
    ax2.set_ylabel("Validation MiniLM Cosine")
    ax2.set_title("(b) Inference Decoding & Consensus Reranking")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    # Compute per-category breakdown & quantiles on Final predictions
    categories = {
        "Person / Action": ["man", "woman", "boy", "girl", "child", "people", "person", "player", "rider"],
        "Animal": ["dog", "cat", "horse", "bird", "cow", "sheep", "animal"],
        "Vehicle / Transport": ["car", "bus", "train", "airplane", "plane", "bicycle", "bike", "motorcycle", "boat"],
        "Indoor / Furniture": ["couch", "chair", "table", "bed", "desk", "room", "kitchen", "computer", "television"],
        "Outdoor / Nature": ["grass", "field", "water", "beach", "street", "road", "sky", "snow", "tree"],
    }
    cat_stats = {}
    base_df = pd.read_csv(root / "experiments/runs/exp01_resnet50_lstm/val_predictions.csv")
    _, base_per, base_m = ev.evaluate_predictions(base_df["image_id"], base_df["description"], return_per_image=True)
    merged_final["base_cos"] = base_per
    merged_final["base_pred"] = base_m["predicted_description"]

    for cname, kws in categories.items():
        mask = merged_final["reference_description"].str.lower().apply(
            lambda s: any(f" {w} " in f" {s.replace('.', ' ')} " for w in kws)
        )
        sub = merged_final[mask]
        cat_stats[cname] = {
            "count": int(len(sub)),
            "base_mean": float(sub["base_cos"].mean()),
            "final_mean": float(sub["final_cos"].mean()),
            "delta": float(sub["final_cos"].mean() - sub["base_cos"].mean()),
        }

    # Quantiles
    quant_stats = {}
    for lbl, arr in per_image_map.items():
        quant_stats[lbl] = {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
            "ge_08": float(np.mean(arr >= 0.8) * 100.0),
            "lt_03": float(np.mean(arr < 0.3) * 100.0),
        }

    return {"categories": cat_stats, "quantiles": quant_stats, "merged": merged_final}


def draw_qualitative_grid(root: Path, merged: pd.DataFrame, out_path: Path) -> None:
    df = merged.copy()
    df["gain"] = df["final_cos"] - df["base_cos"]

    # Pick 2 diverse strong gains + 2 instructive failure cases for compact 1x4 figure
    pos_cands = df[(df["final_cos"] >= 0.85) & (df["gain"] >= 0.25)].sort_values("gain", ascending=False)
    selected_rows = []
    used_words = set()
    for _, r in pos_cands.iterrows():
        ref = r["reference_description"]
        tag = next((w for w in ["bed", "bike", "horse", "dog", "cat", "airplane", "bus", "woman", "man"] if w in ref), "other")
        if tag not in used_words:
            selected_rows.append(("Success", r))
            used_words.add(tag)
        if len(selected_rows) == 2:
            break

    neg_cands = df[df["final_cos"] < 0.25].sort_values("final_cos", ascending=True)
    for _, r in neg_cands.head(2).iterrows():
        selected_rows.append(("Failure", r))

    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.35))
    for ax, (kind, row) in zip(axes.flat, selected_rows):
        img_path = root / "Validation" / f"{row['image_id']}.jpg"
        with Image.open(img_path) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#238b45" if kind == "Success" else "#cb181d")
            sp.set_linewidth(1.4)

        def _wrap(s: str, width: int = 27) -> str:
            words = s.split()
            lines, cur = [], ""
            for w in words:
                if len(cur) + len(w) + 1 > width:
                    lines.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}".strip()
            if cur:
                lines.append(cur)
            return "\n".join(lines[:3])

        caption = (
            f"Ref: {_wrap(row['reference_description'])}\n"
            f"LSTM ({row['base_cos']:.2f}): {_wrap(row['base_pred'])}\n"
            f"Final ({row['final_cos']:.2f}): {_wrap(row['predicted_description'])}"
        )
        ax.set_xlabel(caption, fontsize=4.85, labelpad=3)
        ax.set_title(f"{row['image_id']} ({kind})", fontsize=6.4, pad=2.5, color="#1a5e2a" if kind == "Success" else "#99000d")

    fig.subplots_adjust(wspace=0.28)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=default_root)
    parser.add_argument("--fig-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.data_root.resolve()
    fig_dir = (args.fig_dir or (root / "report_build" / "figures")).resolve()
    fig_dir.mkdir(parents=True, exist_ok=True)

    ev = MiniLMSimilarityEvaluator(root / "Text_Embedding_Model", root / "Validation_Labels.csv")

    draw_architecture_diagram(fig_dir / "fig1_architecture.pdf")
    draw_progression_and_curves(root, fig_dir / "fig2_progression.pdf")
    diag = draw_diagnostics(root, ev, fig_dir / "fig3_diagnostics.pdf")
    draw_qualitative_grid(root, diag["merged"], fig_dir / "fig4_qualitative.pdf")

    summary = {"categories": diag["categories"], "quantiles": diag["quantiles"]}
    (root / "experiments" / "analysis_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Generated all figures in", fig_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
