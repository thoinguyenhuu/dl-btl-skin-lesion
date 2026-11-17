# -*- coding: utf-8 -*-
"""Phan tich attention map (CLS -> patch tokens) cho DINOv2 ViT-S + LoRA va bang loi theo lop.

Dung cho phan phan tich ket qua:
- Ve attention map tren ca dung va ca sai (so sanh giua clean vs artifact, hoac baseline vs proposed).
- In top cap nham lan tu confusion matrix.

Cach hoat dong voi LoRA + timm ViT (ke ca khi fused_attn bat):
- Hook lay output cua `blocks[-1].attn.qkv` -> tinh truc tiep softmax(Q @ K^T / sqrt(d_k))
  giua CLS token (vi tri 0) va 256 patch tokens (16x16 cho anh 224px, patch 14).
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
from PIL import Image, ImageDraw
from torchvision import transforms

from artifacts import add_artifacts
from eval_ckpt import EvalDataset, load_model
from evaluate import CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_last_cls_attention(model, x):
    """Tra ve (logits, attn_grid) voi attn_grid shape (B, 16, 16) chuan hoa [0, 1]."""
    base = model.base_model.model if hasattr(model, "base_model") else model
    blk = base.blocks[-1]
    attn_mod = blk.attn
    captured = {}

    def hook(_mod, _inp, out):
        captured["qkv"] = out.detach()

    h = attn_mod.qkv.register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(x)
    finally:
        h.remove()

    qkv = captured["qkv"]  # (B, N, 3 * D)
    bsz, n_tok, three_d = qkv.shape
    num_heads = attn_mod.num_heads
    head_dim = (three_d // 3) // num_heads
    qkv = qkv.reshape(bsz, n_tok, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]  # (B, H, N, d)
    # CLS (idx 0) -> tat ca token (1 + reg_tokens + 256 patches)
    cls_attn = (q[:, :, :1, :] @ k.transpose(-2, -1)) * (head_dim ** -0.5)
    cls_attn = cls_attn.softmax(dim=-1).squeeze(2).mean(dim=1)  # (B, N)
    # DINOv2 ViT-S/14 mac dinh co 1 CLS + 256 patch (hoac co register tokens o dau)
    patch_attn = cls_attn[:, -256:]
    grid = patch_attn.reshape(bsz, 16, 16).cpu().numpy()
    mn = grid.reshape(bsz, -1).min(axis=1)[:, None, None]
    mx = grid.reshape(bsz, -1).max(axis=1)[:, None, None]
    grid = (grid - mn) / np.clip(mx - mn, 1e-8, None)
    return logits.cpu(), grid


def overlay_heatmap(rgb_pil: Image.Image, grid_16: np.ndarray, alpha: float = 0.48) -> Image.Image:
    """Phu ban do nhiet (do -> vang -> xanh duong) len anh RGB 224x224."""
    hm = Image.fromarray((grid_16 * 255).astype(np.uint8)).resize(rgb_pil.size, Image.BILINEAR)
    v = np.asarray(hm, dtype=np.float32) / 255.0
    # Bang mau don gian khong can matplotlib: lam -> luc -> vang -> do
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    heat = np.stack([r, g, b], axis=-1) * 255.0
    base = np.asarray(rgb_pil, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base + alpha * heat, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def print_top_confusions(cm, classes=CLASSES, top_k=10):
    pairs = []
    cm = np.asarray(cm)
    for i in range(len(classes)):
        row_sum = max(1, int(cm[i].sum()))
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), cm[i, j] / row_sum, classes[i], classes[j]))
    pairs.sort(reverse=True)
    print("Top nham lan (true -> pred):")
    for cnt, frac, t, p in pairs[:top_k]:
        print(f"  {t:>4} -> {p:<4}: {cnt:4d} ({frac:5.1%})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pred_csv", required=True, help="pred_<fold>_clean.csv de chon ca dung/sai")
    ap.add_argument("--split", default="data/split.csv")
    ap.add_argument("--fold", default="test")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--severity", default="heavy")
    ap.add_argument("--art_seed", type=int, default=42)
    ap.add_argument("--n_cases", type=int, default=6)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    gt = {r["image"]: r["label"] for r in csv.DictReader(open(args.split)) if r["fold"] == args.fold}
    correct, wrong = [], []
    with open(args.pred_csv) as f:
        for r in csv.DictReader(f):
            img_id = r["image"]
            if img_id not in gt:
                continue
            probs = [float(r[c]) for c in CLASSES]
            pred_c = CLASSES[int(np.argmax(probs))]
            true_c = gt[img_id]
            conf = max(probs)
            item = (conf, img_id, true_c, pred_c)
            if pred_c == true_c:
                correct.append(item)
            else:
                wrong.append(item)
    # Chon ca dung tu tin cao va ca sai dac trung (khong MEL->NV bo sot)
    correct.sort(reverse=True)
    wrong.sort(reverse=True)
    chosen = [("correct", x) for x in correct[: args.n_cases // 2]] + [
        ("wrong", x) for x in wrong[: args.n_cases - args.n_cases // 2]
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(args.ckpt, device)
    pre_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    post_tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    # Tao bang anh: moi dong 1 ca (clean | clean+attn | dirty | dirty+attn)
    w, h = 224, 224
    canvas = Image.new("RGB", (w * 4, h * len(chosen)), (255, 255, 255))
    summary = []
    for row_idx, (tag, (conf, img_id, true_c, pred_c)) in enumerate(chosen):
        raw = Image.open(os.path.join(args.data, img_id + ".jpg")).convert("RGB")
        clean_pil = pre_tfm(raw)
        rng = random.Random(args.art_seed + (zlib.crc32(img_id.encode("utf-8")) & 0xFFFFFFFF))
        dirty_pil = add_artifacts(clean_pil, severity=args.severity, rng=rng)
        xb = torch.stack([post_tfm(clean_pil), post_tfm(dirty_pil)]).to(device)
        logits, grids = get_last_cls_attention(model, xb)
        probs = logits.softmax(1).numpy()
        p_clean = CLASSES[int(probs[0].argmax())]
        p_dirty = CLASSES[int(probs[1].argmax())]

        tiles = [
            clean_pil.copy(),
            overlay_heatmap(clean_pil, grids[0]),
            dirty_pil.copy(),
            overlay_heatmap(dirty_pil, grids[1]),
        ]
        draw0 = ImageDraw.Draw(tiles[0])
        draw0.text((6, 6), f"{tag}: {img_id} GT={true_c} P={p_clean}", fill=(255, 255, 0))
        draw2 = ImageDraw.Draw(tiles[2])
        draw2.text((6, 6), f"{args.severity}: P={p_dirty}", fill=(255, 255, 0))

        for col_idx, t in enumerate(tiles):
            canvas.paste(t, (col_idx * w, row_idx * h))
        summary.append({
            "tag": tag, "image": img_id, "true": true_c,
            "pred_clean": p_clean, "conf_clean": float(probs[0].max()),
            "pred_dirty": p_dirty, "conf_dirty": float(probs[1].max()),
        })

    out_png = os.path.join(args.out_dir, f"attn_{args.fold}_{args.severity}.png")
    canvas.save(out_png)
    with open(os.path.join(args.out_dir, f"attn_{args.fold}_{args.severity}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Da luu:", out_png)


if __name__ == "__main__":
    main()
