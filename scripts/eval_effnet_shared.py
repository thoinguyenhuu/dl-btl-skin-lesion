# -*- coding: utf-8 -*-
"""Cham checkpoint EfficientNet-B0 cua ban cung nhom tren CUNG bo test voi nhanh DINOv2.

Muc dich: dat hai backbone vao mot bang so sanh cong bang. Khong train, khong chon gi tren test.

- Cung 6.191 anh test ISIC 2019 non-UNK (data/split.csv, fold=test).
- Cung bo ve artifact `src/artifacts.add_artifacts`, cung seed tung anh
  (art_seed + crc32(image_id)), muc light/heavy, ve len crop 224 nhu eval_ckpt.py.
- Cung metric `src/evaluate.compute_metrics`; PAD-UFES-20 cham argmax trong 6 lop co anh xa.

Hai che do du lieu anh ISIC:
- native : anh test goc -> Resize(256) canh ngan -> CenterCrop(224), co exif_transpose.
           Day dung la tien xu ly luc EfficientNet duoc train (data.py cua ban cung nhom).
- square : anh test da ep vuong 256x256 (prepare_external_data.py) -> cung pipeline,
           tuc la dung tung pixel anh ma cac run DINOv2 da cham. Dung de do anh huong
           cua khac biet tien xu ly.

Ham `make_effnet` chep lai tu model.py cua ban cung nhom (torchvision efficientnet_b0,
thay lop Linear cuoi bang 8 lop). Phan con lai tai su dung code trong src/.
"""
import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix
from torchvision.models import efficientnet_b0

from eval_ckpt import PAD_CLASSES, PAD_IDXS, EvalDataset, load_pad_items, save_pred_csv
from evaluate import CLASSES, compute_metrics


def make_effnet(path, device):
    """Nap best.pt cua experiment.py (keys: model_state_dict, classes, image_size)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert tuple(state["classes"]) == tuple(CLASSES), state["classes"]
    assert state["image_size"] == 224
    model = efficientnet_b0(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    model.load_state_dict(state["model_state_dict"])  # strict: thieu/du key la loi
    return model.to(device).eval(), state


class NativeEvalDataset(EvalDataset):
    """Giong EvalDataset, chi them exif_transpose nhu data.py cua nhanh EfficientNet."""

    def __getitem__(self, i):
        img_id, label_str = self.items[i]
        with Image.open(self._find_path(img_id)) as opened:
            img = ImageOps.exif_transpose(opened).convert("RGB")
        crop = self.pre_tfm(img)
        if self.severity != "clean":
            import random, zlib
            from artifacts import add_artifacts
            rng = random.Random(self.art_seed + (zlib.crc32(img_id.encode("utf-8")) & 0xFFFFFFFF))
            crop = add_artifacts(crop, severity=self.severity, rng=rng, types=self.art_types)
        return self.post_tfm(crop), img_id, label_str


def predict(model, dataset, args, device):
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, shuffle=False,
                                         num_workers=args.workers, pin_memory=device == "cuda")
    probs, ids, labs = [], [], []
    with torch.inference_mode():
        for xb, b_ids, b_labs in loader:
            logits = model(xb.to(device, non_blocking=True))  # fp32, logits goc
            probs.append(logits.float().softmax(1).cpu().numpy())
            ids.extend(b_ids)
            labs.extend(b_labs)
    return np.concatenate(probs), ids, labs


def score(probs, labs, classes):
    y_true = np.array([classes.index(l) for l in labs])
    res = compute_metrics(probs, y_true, classes)
    res["confusion_matrix"] = confusion_matrix(y_true, probs.argmax(1)).tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="duong dan E*_s42/best.pt")
    ap.add_argument("--split", default=os.path.join(ROOT, "data/split.csv"))
    ap.add_argument("--native_dir", required=True)
    ap.add_argument("--square_dir", required=True)
    ap.add_argument("--pad_dir", default=None)
    ap.add_argument("--pad_csv", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--art_seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(args.split, newline="") as f:
        items = [(r["image"], r["label"]) for r in csv.DictReader(f) if r["fold"] == "test"]
    assert len(items) == 6191, len(items)

    rows = []
    for ckpt in args.ckpts:
        name = os.path.basename(os.path.dirname(ckpt))
        model, _ = make_effnet(ckpt, device)
        for mode, root, cls in (("native", args.native_dir, NativeEvalDataset),
                                ("square", args.square_dir, EvalDataset)):
            out = os.path.join(args.out, name, mode)
            os.makedirs(out, exist_ok=True)
            for sev in ("clean", "light", "heavy"):
                ds = cls(items, root, severity=sev, art_seed=args.art_seed)
                probs, ids, labs = predict(model, ds, args, device)
                res = score(probs, labs, CLASSES)
                save_pred_csv(f"{out}/pred_test_{sev}.csv", ids, probs)
                with open(f"{out}/metrics_test_{sev}.json", "w") as f:
                    json.dump(res, f, indent=2)
                rows.append(dict(run=name, data=mode, condition=sev, macro_f1=res["macro_f1"],
                                 recall_mel=res["recall_mel"], balanced_accuracy=res["balanced_accuracy"],
                                 ece=res["ece"], mean_auroc=res["mean_auroc"]))
                print(f"{name} {mode:6s} {sev:5s} F1={res['macro_f1']:.4f} recMEL={res['recall_mel']:.4f} "
                      f"balAcc={res['balanced_accuracy']:.4f} ECE={res['ece']:.4f}", flush=True)
        if args.pad_dir:
            items_pad = load_pad_items(args.pad_csv)
            ds = NativeEvalDataset(items_pad, args.pad_dir, severity="clean", art_seed=args.art_seed)
            probs8, ids, labs = predict(model, ds, args, device)
            out = os.path.join(args.out, name, "native")
            save_pred_csv(f"{out}/pred_pad_clean.csv", ids, probs8)
            res = score(probs8[:, PAD_IDXS], labs, PAD_CLASSES)  # argmax trong 6 lop co anh xa
            with open(f"{out}/metrics_pad_clean.json", "w") as f:
                json.dump(res, f, indent=2)
            rows.append(dict(run=name, data="native", condition="pad", macro_f1=res["macro_f1"],
                             recall_mel=res["recall_mel"], balanced_accuracy=res["balanced_accuracy"],
                             ece=res["ece"], mean_auroc=res["mean_auroc"]))
            print(f"{name} PAD F1={res['macro_f1']:.4f} recMEL={res['recall_mel']:.4f}", flush=True)

    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Saved", os.path.join(args.out, "summary.csv"))


if __name__ == "__main__":
    main()
