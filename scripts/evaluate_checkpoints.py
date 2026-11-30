"""Re-evaluate the nine saved checkpoints on the saved test split (GPU).

    python scripts/evaluate_checkpoints.py [folder holding split_data/test and the nine .pth files]

Default folder: /kaggle/input (the script was run as a Kaggle GPU job).

Uses the preprocessing and model definitions of the training and ensemble notebooks. Writes
per-checkpoint, per-backbone and full-ensemble metrics, the ensemble class probabilities, and
the md5 of every checkpoint file.
"""
import hashlib
import json
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=False)

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             roc_auc_score)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

INPUT_ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 123, 999]
NUM_CLASSES = 40
PREFIX = {"B0": "efficientnet", "V2S": "effnetv2", "Swin": "swin"}
BUILDERS = {"B0": "efficientnet_b0", "V2S": "tf_efficientnetv2_s.in21k_ft_in1k",
            "Swin": "swin_tiny_patch4_window7_224"}


def find_test_dir():
    for root, dirs, _ in os.walk(INPUT_ROOT):
        if root.replace("\\", "/").endswith("split_data") and "test" in dirs:
            return os.path.join(root, "test")
    raise SystemExit("test split not found")


def find_file(name):
    hits = []
    for root, _, files in os.walk(INPUT_ROOT):
        if name in files:
            hits.append(os.path.join(root, name))
    if not hits:
        raise SystemExit("missing " + name)
    return sorted(hits)[0], len(hits)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(prob, y):
    pred = prob.argmax(1)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro"),
        "kappa": cohen_kappa_score(y, pred),
        "auc_macro": roc_auc_score(y, prob, multi_class="ovr"),
    }


def infer(model, loader):
    out, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            out.append(torch.softmax(model(x.to(DEVICE)), dim=1).cpu().numpy())
            labels.append(y.numpy())
    return np.vstack(out).astype(np.float64), np.concatenate(labels)


def main():
    tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    ds = datasets.ImageFolder(find_test_dir(), transform=tfm)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
    print("test images:", len(ds), "| classes:", len(ds.classes), flush=True)

    checksums, rows, probs, y_true = {}, [], {}, None
    for bb in BUILDERS:
        for seed in SEEDS:
            fname = f"{PREFIX[bb]}_seed{seed}.pth"
            path, copies = find_file(fname)
            checksums[fname] = {"md5": md5(path), "bytes": os.path.getsize(path), "copies_found": copies}
            model = timm.create_model(BUILDERS[bb], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
            model.load_state_dict(torch.load(path, map_location=DEVICE))
            model.eval()
            probs[(bb, seed)], y_true = infer(model, loader)
            rows.append({"what": "checkpoint", "name": f"{bb} seed {seed}", **metrics(probs[(bb, seed)], y_true)})
            print("  ", rows[-1], flush=True)
            del model
            torch.cuda.empty_cache()

    for bb in BUILDERS:                                  # Table II rows 1-3: mean of the three per-seed metrics
        per_seed = [metrics(probs[(bb, s)], y_true) for s in SEEDS]
        rows.append({"what": "backbone, mean of 3 seeds", "name": bb,
                     **{k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]}})
    full = np.mean(list(probs.values()), axis=0)         # Eq. (6): uniform average over the nine checkpoints
    rows.append({"what": "full, 9 checkpoints averaged", "name": "B0 + V2S + Swin", **metrics(full, y_true)})

    pd.DataFrame(rows).to_csv("verification_metrics.csv", index=False)
    json.dump({"checksums": checksums, "timm": timm.__version__, "torch": torch.__version__, "device": DEVICE},
              open("verification_info.json", "w"), indent=1)
    np.savez_compressed("test_probabilities.npz", y_true=y_true, full=full.astype(np.float32))
    print(pd.DataFrame(rows).to_string())
    print("done")


if __name__ == "__main__":                               # needed for DataLoader workers on Windows
    main()
