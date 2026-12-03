"""从已保留的逐轮日志重绘报告中的验证曲线。"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

source = Path(__file__).resolve().parent
artifacts = source.parents[1]
runs = artifacts / "runs"
matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "font.size": 8.5,
                             "pdf.fonttype": 42, "axes.linewidth": 0.7})
fig, ax = plt.subplots(figsize=(3.16, 2.0))
for name, color, line, marker in [("G0", "#475569", "--", "s"), ("G1", "#0d6385", "-", "o")]:
    rows = [json.loads(row) for row in (runs / f"{name}_seed2205/metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    ax.plot([r["epoch"] for r in rows], [r["validation_score"] for r in rows],
            label=name, color=color, linestyle=line, marker=marker, markersize=2.4, linewidth=1.2)
    best = max(rows, key=lambda row: row["validation_score"])
    ax.scatter(best["epoch"], best["validation_score"], s=29, marker=marker, facecolor="white",
               edgecolor=color, linewidth=1.05, zorder=5)
r0 = json.loads((runs / "R0_resnet18_top1/summary.json").read_text(encoding="utf-8"))["score"]
ax.axhline(r0, color="#98612f", linestyle=":", linewidth=1.2, label="R0")
ax.set(xlabel="Epoch", ylabel="Validation mean cosine", xlim=(0.7, 19.4), ylim=(0.383, 0.538),
       xticks=[1, 4, 8, 12, 16, 19], yticks=[0.40, 0.44, 0.48, 0.52])
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#d6dde4", linewidth=0.5)
ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, ncols=3, columnspacing=0.9, handlelength=1.6)
fig.savefig(source / "validation_curve.pdf", bbox_inches="tight", pad_inches=0.035)
