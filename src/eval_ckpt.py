# -*- coding: utf-8 -*-
"""Suy luan & danh gia checkpoint DINOv2 + LoRA tren val / test (clean, light, heavy) hoac PAD-UFES-20.

Cach dung:
    python eval_ckpt.py --ckpt runs/baseline_seed0/best.pt --fold val --severities clean light heavy
    python eval_ckpt.py --ckpt runs/baseline_seed0/best.pt --fold pad --pad_dir /content/pad --pad_csv /content/pad/metadata.csv
"""
import argparse
import csv
import json
import os
import random
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from artifacts import add_artifacts
from evaluate import CLASSES, compute_metrics, print_metrics

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PAD_TO_ISIC = {
    "ACK": "AK",
    "BCC": "BCC",
    "MEL": "MEL",
    "NEV": "NV",
    "SCC": "SCC",
    "SEK": "BKL",
}
PAD_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "SCC"]
PAD_IDXS = [CLASSES.index(c) for c in PAD_CLASSES]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--fold", choices=["val", "test", "pad"], default="val")
    p.add_argument("--split", default="data/split.csv")
    p.add_argument("--data", default="data/isic2019_256/train-image/image")
    p.add_argument("--severities", nargs="+", choices=["clean", "light", "heavy"], default=["clean", "light", "heavy"])
    p.add_argument("--art_types", nargs="*", default=None, help="chi dinh loai artifact de phan tich rieng")
    p.add_argument("--art_seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--pad_dir", default=None)
    p.add_argument("--pad_csv", default=None)
    return p.parse_args(argv)


class EvalDataset(Dataset):
    def __init__(self, items, root, severity="clean", art_seed=42, is_pad=False, art_types=None):
        self.items = items
        self.root = root
        self.severity = severity
        self.art_seed = art_seed
        self.is_pad = is_pad
        self.art_types = art_types
        self.pre_tfm = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
        ])
        self.post_tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.items)

    def _find_path(self, img_id):
        for ext in ("", ".jpg", ".png", ".jpeg"):
            p = os.path.join(self.root, img_id + ext)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"Khong tim thay anh {img_id} trong {self.root}")

    def __getitem__(self, i):
        img_id, label_str = self.items[i]
        img = Image.open(self._find_path(img_id)).convert("RGB")
        crop = self.pre_tfm(img)
        if self.severity != "clean":
            rng = random.Random(self.art_seed + (zlib.crc32(img_id.encode("utf-8")) & 0xFFFFFFFF))
            crop = add_artifacts(crop, severity=self.severity, rng=rng, types=self.art_types)
        return self.post_tfm(crop), img_id, label_str


def load_model(ckpt_path, device):
    import timm
    from peft import LoraConfig, get_peft_model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cargs = ckpt.get("args", {})
    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=not cargs.get("no_pretrained", False),
        num_classes=len(CLASSES),
        img_size=224,
    )
    cfg = LoraConfig(
        r=cargs.get("lora_r", 8),
        lora_alpha=cargs.get("lora_alpha", 16),
        target_modules=cargs.get("lora_targets", ["qkv"]),
        modules_to_save=["head"],
    )
    model = get_peft_model(model, cfg)
    res = model.load_state_dict(ckpt["state"], strict=False)
    bad = [k for k in res.missing_keys if "lora" in k or "head" in k or "modules_to_save" in k]
    assert not bad, f"Checkpoint thieu key quan trong: {bad}"
    assert not res.unexpected_keys, f"Checkpoint du key la: {res.unexpected_keys}"
    return model.to(device).eval(), ckpt


def run_eval_pass(model, items, data_root, severity, args, device, is_pad=False):
    ds = EvalDataset(items, data_root, severity=severity, art_seed=args.art_seed,
                     is_pad=is_pad, art_types=args.art_types)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                        pin_memory=(device == "cuda"))
    amp_ctx = torch.amp.autocast(
        device_type=device, dtype=torch.float16 if args.fp16 else torch.bfloat16,
        enabled=device == "cuda" and (args.fp16 or args.bf16))

    all_probs, all_ids, all_labs = [], [], []
    with torch.no_grad():
        for xb, ids, labs in loader:
            xb = xb.to(device, non_blocking=True)
            with amp_ctx:
                logits = model(xb)
            # Suy luan luon dung logits goc (khong cong log_prior)
            probs = logits.float().softmax(dim=1).cpu().numpy()
            all_probs.append(probs)
            all_ids.extend(ids)
            all_labs.extend(labs)

    return np.concatenate(all_probs, axis=0), all_ids, all_labs


def save_pred_csv(path, ids, probs):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image"] + CLASSES)
        for img_id, row in zip(ids, probs):
            w.writerow([img_id] + [f"{x:.6f}" for x in row])


def load_pad_items(pad_csv):
    items = []
    with open(pad_csv, newline="") as f:
        for r in csv.DictReader(f):
            diag = r["diagnostic"].strip()
            if diag in PAD_TO_ISIC:
                items.append((r["img_id"].strip(), PAD_TO_ISIC[diag]))
    return items


def main(argv=None):
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.fp16 and args.bf16:
        raise ValueError("Choose fp16 or bf16")
    if args.bf16 and (device != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 requires supported CUDA hardware")
    if args.fp16 and device != "cuda":
        raise ValueError("fp16 requires CUDA")
    out_dir = args.out_dir or os.path.dirname(args.ckpt) or "."
    os.makedirs(out_dir, exist_ok=True)

    model, _ = load_model(args.ckpt, device)

    if args.fold == "pad":
        assert args.pad_dir and args.pad_csv, "PAD-UFES-20 can --pad_dir va --pad_csv"
        items = load_pad_items(args.pad_csv)
        probs8, ids, labs = run_eval_pass(model, items, args.pad_dir, "clean", args, device, is_pad=True)
        save_pred_csv(f"{out_dir}/pred_pad_clean.csv", ids, probs8)
        # Quy tac da thong nhat giua hai nhom: argmax trong 6 lop co anh xa
        probs6 = probs8[:, PAD_IDXS]
        y_true6 = np.array([PAD_CLASSES.index(l) for l in labs])
        res = compute_metrics(probs6, y_true6, PAD_CLASSES)
        res["confusion_matrix"] = confusion_matrix(y_true6, probs6.argmax(1)).tolist()
        print_metrics(res, "PAD-UFES-20 (6-class mapped)")
        with open(f"{out_dir}/metrics_pad_clean.json", "w") as f:
            json.dump(res, f, indent=2)
        return

    with open(args.split, newline="") as f:
        items = [(r["image"], r["label"]) for r in csv.DictReader(f) if r["fold"] == args.fold]
    assert items, f"Khong co anh nao trong fold={args.fold}"

    tag = ("_" + "-".join(args.art_types)) if args.art_types else ""
    summary = {}
    for sev in args.severities:
        condition_tag = "" if sev == "clean" else tag
        probs, ids, labs = run_eval_pass(model, items, args.data, sev, args, device)
        save_pred_csv(f"{out_dir}/pred_{args.fold}_{sev}{condition_tag}.csv", ids, probs)
        y_true = np.array([CLASSES.index(l) for l in labs])
        res = compute_metrics(probs, y_true, CLASSES)
        res["confusion_matrix"] = confusion_matrix(y_true, probs.argmax(1)).tolist()
        print(f"\n=== {args.fold.upper()} [{sev}{tag}] ===")
        print_metrics(res, f"fold={args.fold}, sev={sev}{tag}")
        with open(f"{out_dir}/metrics_{args.fold}_{sev}{condition_tag}.json", "w") as f:
            json.dump(res, f, indent=2)
        summary[sev] = {k: res[k] for k in ("macro_f1", "recall_mel", "balanced_accuracy", "ece", "mean_auroc")}

    print("\n--- TOM TAT ---")
    for sev, m in summary.items():
        print(f"{sev:>6}: macroF1={m['macro_f1']:.4f}  recMEL={m['recall_mel']:.4f}  "
              f"balAcc={m['balanced_accuracy']:.4f}  ECE={m['ece']:.4f}  mAUC={m['mean_auroc']:.4f}")


if __name__ == "__main__":
    main()
