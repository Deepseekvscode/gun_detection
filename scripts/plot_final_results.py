#!/usr/bin/env python3
"""Draw the README chart from the selected final metric JSON."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
source = ROOT / "results/COCO_Standard_Test_20261216_110516/all_metrics.json"
rows = json.loads(source.read_text())
labels = ["YOLO11n", "Faster R-CNN", "SSDLite320"]
colors = ["#167a9c", "#d1812c", "#785cb0"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1.35, 1]})
groups = [(["precision", "recall", "F1"], ["Precision", "Recall", "F1-score"], "At confidence 0.50 and IoU 0.50"),
          (["AP50", "AP50_95"], ["AP50", "AP50–95"], "COCO average precision")]
for axis, (keys, names, subtitle) in zip(axes, groups):
    x = np.arange(len(keys))
    width = 0.23
    for i, row in enumerate(rows):
        values = [100 * row[key] for key in keys]
        bars = axis.bar(x + (i - 1) * width, values, width=width, color=colors[i], label=labels[i])
        axis.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3, fontsize=8)
    axis.set_xticks(x, names)
    axis.set_ylim(0, 104)
    axis.set_yticks(np.arange(0, 101, 20))
    axis.set_ylabel("Percent")
    axis.set_title(subtitle, fontsize=11, pad=14)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.18)
fig.suptitle("Final test results · 498 images / 434 labeled objects", fontsize=16, fontweight="bold", y=0.99)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.015))
fig.tight_layout(rect=(0, 0.05, 1, 0.93))
destination = ROOT / "assets/final_test_comparison.png"
destination.parent.mkdir(exist_ok=True)
fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(destination)
