# -*- coding: utf-8 -*-
"""Tao split.csv cho ISIC 2019 (train/val 85/15 theo lesion_id) + test chinh thuc.

Cach dung:
    python scripts/make_split.py --data_dir data/isic2019_256 --out data/split.csv --seed 0

Luat chia:
- Train/val = 85/15, tach THEO lesion_id de anh cung toan thu cung phia.
- Anh co lesion_id trong -> moi anh la 1 nhom rieng.
- Test = tap test chinh thuc, loai anh UNK, ghi ro trong bao cao.
- Chi dung bien train de tinh gi do (khong doc test).

Cot ra: image,label,fold  (fold in {train,val,test})
"""
import argparse
import csv
import random
from collections import Counter, defaultdict


CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def read_ground_truth(path):
    """Tra ve dict {image: label}. Kiem moi anh dung 1 nhan, cho phep UNK o train."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            labels = [c for c in CLASSES + ["UNK"] if float(r[c]) == 1.0]
            assert len(labels) == 1, f"{r['image']}: {labels}"
            out[r["image"]] = labels[0]
    return out


def read_metadata(path):
    """Tra ve dict {image: lesion_id hoac ''}."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[r["image"]] = (r.get("lesion_id") or "").strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/isic2019_256")
    ap.add_argument("--out", default="data/split.csv")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # ---- Train/val ----
    gt = read_ground_truth(f"{args.data_dir}/ISIC_2019_Training_GroundTruth.csv")
    lesion = read_metadata(f"{args.data_dir}/ISIC_2019_Training_Metadata.csv")

    # Nhom anh theo lesion_id; anh trong lesion_id -> nhom 1 anh (image, label).
    groups = defaultdict(list)
    for img, label in gt.items():
        lid = lesion.get(img, "")
        groups[lid if lid else f"__solo__{img}"].append((img, label))
    print(f"Train images: {len(gt)}, groups (lesion + solo): {len(groups)}")

    # Xao truc nhom roi chia 85/15 theo SO nhom, chon nguong de gan 15% anh val.
    keys = sorted(groups)  # sorted -> xac dinh
    rng.shuffle(keys)

    n_imgs = len(gt)
    target_val = round(args.val_frac * n_imgs)
    val_imgs, train_imgs = [], []
    val_count = 0
    for k in keys:
        grp = groups[k]
        if val_count + len(grp) <= target_val:
            val_imgs += grp
            val_count += len(grp)
        else:
            train_imgs += grp
    print(f"Split theo nhom: train={len(train_imgs)} ({len(train_imgs)/n_imgs:.1%}), "
          f"val={len(val_imgs)} ({len(val_imgs)/n_imgs:.1%})")

    # Kiem tra khong trung lesion_id giua 2 phia (chac chan theo cach chia nhom).
    assert not ({i for i, _ in train_imgs} & {i for i, _ in val_imgs})

    # ---- Test: bo UNK ----
    test_gt = read_ground_truth(f"{args.data_dir}/ISIC_2019_Test_GroundTruth.csv")
    test_imgs = [(img, lab) for img, lab in test_gt.items() if lab != "UNK"]
    print(f"Test images: {len(test_imgs)} (da loai {len(test_gt) - len(test_imgs)} UNK)")

    # ---- Ghi file ----
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "label", "fold"])
        for img, lab in train_imgs:
            w.writerow([img, lab, "train"])
        for img, lab in val_imgs:
            w.writerow([img, lab, "val"])
        for img, lab in test_imgs:
            w.writerow([img, lab, "test"])
    print(f"Da ghi {args.out}: {len(train_imgs) + len(val_imgs) + len(test_imgs)} dong")

    # ---- Thong ke kiem tra ----
    for fold, items in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
        dist = Counter(l for _, l in items)
        print(f"{fold:>5}: " + "  ".join(f"{c}={dist[c]}" for c in CLASSES))

    # Kiem tra trung lesion_id train/val (banner bug neu co)
    lids_train = {lesion.get(i, "") for i, _ in train_imgs if lesion.get(i, "")}
    lids_val = {lesion.get(i, "") for i, _ in val_imgs if lesion.get(i, "")}
    leak = lids_train & lids_val
    print(f"lesion_id trung train/val: {len(leak)} (phai = 0)")


if __name__ == "__main__":
    main()
