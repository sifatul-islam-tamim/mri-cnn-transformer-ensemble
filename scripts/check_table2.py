"""Check the backbone and proposed-ensemble rows of Table II, the abstract, the seed ranges and the
other numbers quoted in the text against the saved outputs.

Runs on CPU in a few seconds. Exits with an error if a value is not reproduced.

    python scripts/check_table2.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             roc_auc_score)

RESULTS = Path(__file__).resolve().parent.parent / "results"
NOTEBOOKS = RESULTS.parent / "notebooks"
TRAIN_NOTEBOOKS = ["1_train_efficientnet_b0.ipynb", "2_train_efficientnetv2_s.ipynb", "3_train_swin_tiny.ipynb"]
METRICS = ["accuracy", "balanced_acc", "f1_macro", "kappa", "auc_macro"]

# Table II as printed (accuracy, balanced accuracy, macro-F1, kappa, AUC)
TABLE2 = {
    "EfficientNet-B0":          [0.9347, 0.9279, 0.9273, 0.9329, 0.9977],
    "EfficientNetV2-S":         [0.9333, 0.9257, 0.9251, 0.9315, 0.9961],
    "Swin Transformer-Tiny":    [0.9246, 0.9206, 0.9162, 0.9225, 0.9983],
    "Hybrid (proposed, N = 9)": [0.9357, 0.9287, 0.9280, 0.9339, 0.9984],
}
# Section V: macro-F1 range over the three seeds
SEED_RANGE = {"EfficientNet-B0": (0.9250, 0.9304), "EfficientNetV2-S": (0.9235, 0.9277),
              "Swin Transformer-Tiny": (0.9131, 0.9188)}
BACKBONE_FILE = {"EfficientNet-B0": "efficientnet_b0_results.csv", "EfficientNetV2-S": "efficientnetv2_s_results.csv",
                 "Swin Transformer-Tiny": "swin_tiny_results.csv"}


def metrics(prob, y):
    pred = prob.argmax(1)
    return [accuracy_score(y, pred), balanced_accuracy_score(y, pred), f1_score(y, pred, average="macro"),
            cohen_kappa_score(y, pred), roc_auc_score(y, prob, multi_class="ovr")]


def main():
    failures = []

    def check(label, source, got, printed):
        got = [round(float(v), 4) for v in got]
        ok = got == [round(v, 4) for v in printed]
        print(f"{'OK  ' if ok else 'FAIL'} {label:26s} {source:44s} " + "  ".join(f"{v:.4f}" for v in got))
        if not ok:
            failures.append((label, source))

    def claim(text, ok):
        print(f"{'OK  ' if ok else 'FAIL'} {text}")
        if not ok:
            failures.append((text, "text"))

    saved = np.load(RESULTS / "recheck" / "test_probabilities.npz")
    y, prob = saved["y_true"], saved["full"]

    backbone_acc = {}
    print("Table II\n")
    for name, fname in BACKBONE_FILE.items():
        df = pd.read_csv(RESULTS / fname)
        backbone_acc[name] = df.accuracy.mean()
        check(name, f"{fname}, mean of 3 seeds", df[METRICS].mean(), TABLE2[name])
        claim(f"     macro-F1 over the seeds from {SEED_RANGE[name][0]:.4f} to {SEED_RANGE[name][1]:.4f}",
              (round(df.f1_macro.min(), 4), round(df.f1_macro.max(), 4)) == SEED_RANGE[name])
    full = "Hybrid (proposed, N = 9)"
    check(full, "ensemble_results.csv", pd.read_csv(RESULTS / "ensemble_results.csv")[METRICS].iloc[0], TABLE2[full])
    check(full, "recomputed from saved probabilities", metrics(prob, y), TABLE2[full])

    print("\nOther numbers in the text\n")
    acc, bal, f1, _, auc = metrics(prob, y)
    best = max(backbone_acc, key=backbone_acc.get)
    hist, edges = np.histogram(prob.max(1), bins=40, range=(0, 1))
    logs = {n: (NOTEBOOKS / n).read_text(encoding="utf-8") for n in TRAIN_NOTEBOOKS}
    claim("test split of 5,144 images in 40 classes", len(y) == 5144 and len(np.unique(y)) == 40)
    claim("abstract: accuracy 93.57, balanced accuracy 92.87, macro-F1 0.928, AUC 0.9984",
          (round(acc * 100, 2), round(bal * 100, 2), round(f1, 3), round(auc, 4)) == (93.57, 92.87, 0.928, 0.9984))
    claim("best single backbone is EfficientNet-B0 (0.9347); ensemble gain +0.001",
          best == "EfficientNet-B0" and round(acc - backbone_acc[best], 3) == 0.001)
    claim("more than 24 percentage points above the 0.691 of reference [13]", (acc - 0.691) * 100 > 24)
    claim("Fig. 2: confidence density peaks near 0.9", 0.85 <= edges[hist.argmax()] <= 0.95)
    claim("training class sizes from 341 to 1,024", "Min count: 341 Max count: 1024" in logs[TRAIN_NOTEBOOKS[0]])
    claim("25 epochs for each of the 9 training runs",
          all(text.count("Epoch 25/25") == 3 for text in logs.values()))

    if failures:
        raise SystemExit(f"\n{len(failures)} value sets not reproduced: {failures}")
    print("\nAll checked values are reproduced.")


if __name__ == "__main__":
    main()
