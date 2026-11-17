# -*- coding: utf-8 -*-
"""Danh gia file du doan cua bai toan phan loai 8 lop ISIC 2019.

Cach dung:
    python src/evaluate.py --pred pred.csv --gt data/split.csv [--restrict val|test|...]

Metric: macro-F1 (chinh), recall MEL, balanced accuracy, AUROC tung lop, ECE.
File du doan: CSV gom cot `image` + 8 cot xac suat theo thu tu
MEL, NV, BCC, AK, BKL, DF, VASC, SCC.
"""
import argparse
import csv

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def read_pred(path):
    """Doc pred.csv -> dict {image: np.array(8)} theo dung thu tu cot lop."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        assert cols and cols[0] == "image", f"pred.csv phai co cot 'image', thay: {cols}"
        missing = [c for c in CLASSES if c not in cols]
        assert not missing, f"pred.csv thieu cot: {missing}"
        out = {}
        for r in reader:
            out[r["image"]] = np.array([float(r[c]) for c in CLASSES], dtype=np.float64)
    return out


def read_gt(path):
    """Doc split.csv -> dict {image: (label, fold)}."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[r["image"]] = (r["label"], r["fold"])
    return out


def ece(probs, y_true, n_bins=15):
    """Expected Calibration Error (bin theo xac suat cua lop duoc chon)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def compute_metrics(probs, y_true, classes=CLASSES):
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    y_pred = probs.argmax(axis=1)
    mel_idx = classes.index("MEL") if "MEL" in classes else 0
    per_class_f1 = f1_score(y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0)
    auroc = {}
    per_class_recall = {}
    for k, c in enumerate(classes):
        m = y_true == k
        per_class_recall[c] = float((y_pred[m] == k).mean()) if m.any() else float("nan")
        if m.any() and (~m).any() and len(np.unique(probs[:, k])) > 1:
            auroc[c] = float(roc_auc_score(m.astype(int), probs[:, k]))
        else:
            auroc[c] = float("nan")
    valid_aucs = [v for v in auroc.values() if not np.isnan(v)]
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "recall_mel": float((y_pred[y_true == mel_idx] == mel_idx).mean()) if (y_true == mel_idx).any() else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "ece": float(ece(probs, y_true)),
        "mean_auroc": float(np.mean(valid_aucs)) if valid_aucs else float("nan"),
        "auroc": auroc,
        "per_class_recall": per_class_recall,
        "per_class_f1": {c: float(per_class_f1[k]) for k, c in enumerate(classes)},
    }


def print_metrics(res, label="all"):
    print(f"So anh danh gia: {res['n']} ({label})")
    print(f"{'metric':<22}value")
    print(f"{'macro-F1':<22}{res['macro_f1']:.4f}")
    print(f"{'recall MEL':<22}{res['recall_mel']:.4f}")
    print(f"{'balanced accuracy':<22}{res['balanced_accuracy']:.4f}")
    print(f"{'ECE (15 bins)':<22}{res['ece']:.4f}")
    print(f"{'mean AUROC':<22}{res['mean_auroc']:.4f}")
    print("Theo lop (AUROC / recall / F1):")
    for c in res["auroc"]:
        print(f"  {c:<6}AUC={res['auroc'][c]:.4f}  rec={res['per_class_recall'][c]:.4f}  F1={res['per_class_f1'][c]:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", default="data/split.csv")
    ap.add_argument("--restrict", default=None,
                    help="chi danh gia anh thuoc fold nay (train/val/test), mac dinh: tat ca")
    args = ap.parse_args()

    preds = read_pred(args.pred)
    gts = read_gt(args.gt)

    imgs = [i for i, (_, fold) in gts.items()
            if (args.restrict is None or fold == args.restrict) and i in preds]
    skipped = sum(1 for i, (_, fold) in gts.items()
                  if (args.restrict is None or fold == args.restrict) and i not in preds)
    if skipped:
        print(f"CANH BAO: {skipped} anh co trong GT nhung thieu trong pred.csv")

    y_true = np.array([CLASSES.index(gts[i][0]) for i in imgs])
    probs = np.stack([preds[i] for i in imgs])
    res = compute_metrics(probs, y_true, CLASSES)
    print_metrics(res, f"fold={args.restrict or 'all'}")
if __name__ == "__main__":
    main()
