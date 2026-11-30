"""Draw Fig. 3 (seed-wise stability of macro-F1) from the per-seed result files.

    python scripts/fig3_seed_stability.py        # writes figures/fig3_seed_stability_redrawn.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILES = {"EfficientNet-B0": "efficientnet_b0_results.csv", "EfficientNetV2-S": "efficientnetv2_s_results.csv",
         "Swin-Tiny": "swin_tiny_results.csv"}

f1 = {name: pd.read_csv(ROOT / "results" / fname).f1_macro for name, fname in FILES.items()}
labels = list(f1) + ["Proposed\nEnsemble"]
means = [s.mean() for s in f1.values()] + [pd.read_csv(ROOT / "results" / "ensemble_results.csv").f1_macro[0]]
stds = [s.std(ddof=0) for s in f1.values()] + [0.0]      # the ensemble is one model: no spread over seeds

plt.figure(figsize=(3.5, 2.4), dpi=300)
plt.errorbar(labels, means, yerr=stds, fmt="o-", capsize=4, linewidth=1.6, markersize=5)
plt.title("Seed-wise Stability Analysis of Macro-F1 Performance", fontsize=8)
plt.ylabel("Macro F1 Score", fontsize=8)
plt.ylim(0.900, 0.940)
plt.xticks(rotation=15, fontsize=7)
plt.yticks(fontsize=7)
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(ROOT / "figures" / "fig3_seed_stability_redrawn.png")
for label, m, s in zip(labels, means, stds):
    print(f"{label.replace(chr(10), ' '):18s} mean {m:.4f}  std {s:.4f}")
