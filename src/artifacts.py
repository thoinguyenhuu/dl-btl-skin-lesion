# -*- coding: utf-8 -*-
"""Chen artifact tong hop (long, thuoc do, vet muc, vien toi) len anh soi da.

Dung cho 2 viec:
1. Huan luyen consistency loss.
2. Tao bo test co artifact o 2 muc (light / heavy) voi seed co dinh (muc 4 & 7).

Tac dong tren anh PIL RGB (truoc ToTensor/Normalize) de ve pixel that,
chay xac dinh theo rng va giu ty le chuan tren khung 224x224.
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _add_hair(img: Image.Image, rng: random.Random, severity: str, return_mask=False):
    w, h = img.size
    n_hairs = rng.randint(4, 10) if severity == "light" else rng.randint(15, 32)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for _ in range(n_hairs):
        x0, y0 = rng.uniform(-0.1 * w, 1.1 * w), rng.uniform(-0.1 * h, 1.1 * h)
        angle = rng.uniform(0, 2 * math.pi)
        length = rng.uniform(0.25, 0.85) * max(w, h)
        x2 = x0 + math.cos(angle) * length
        y2 = y0 + math.sin(angle) * length
        # Diem uon vuong goc voi day cung de soi long luon cong tu nhien
        nx, ny = -math.sin(angle), math.cos(angle)
        bend = rng.uniform(-0.28, 0.28) * length
        cx = 0.5 * (x0 + x2) + nx * bend
        cy = 0.5 * (y0 + y2) + ny * bend
        pts = []
        steps = 20
        for k in range(steps + 1):
            t = k / steps
            px = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x2
            py = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y2
            pts.append((px, py))
        c = rng.randint(15, 55)
        alpha = rng.randint(120, 195) if severity == "light" else rng.randint(170, 235)
        width = 1 if (severity == "light" or rng.random() < 0.65) else 2
        draw.line(pts, fill=(c, max(0, c - 4), max(0, c - 8), alpha), width=width)
    layer = layer.filter(ImageFilter.GaussianBlur(radius=0.3))
    out = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    return (out, np.asarray(layer.getchannel("A"), dtype=np.float32) / 255) if return_mask else out


def _add_ruler(img: Image.Image, rng: random.Random, severity: str, return_mask=False):
    w, h = img.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    edge = rng.choice(["bottom", "top", "left", "right"])
    dark = rng.random() < 0.8
    col = (25, 25, 25, rng.randint(160, 220)) if dark else (235, 235, 235, 180)
    step = rng.randint(8, 12)
    minor_len = rng.randint(6, 10) if severity == "light" else rng.randint(10, 16)
    major_len = int(minor_len * 1.7)
    thick = 1 if severity == "light" else 2
    offset = rng.randint(4, 14)

    if edge in ("bottom", "top"):
        y_base = h - offset if edge == "bottom" else offset
        sign = -1 if edge == "bottom" else 1
        draw.line([(0, y_base), (w, y_base)], fill=col, width=thick)
        for idx, x in enumerate(range(offset, w - offset, step)):
            tlen = major_len if idx % 5 == 0 else minor_len
            draw.line([(x, y_base), (x, y_base + sign * tlen)], fill=col, width=thick)
    else:
        x_base = w - offset if edge == "right" else offset
        sign = -1 if edge == "right" else 1
        draw.line([(x_base, 0), (x_base, h)], fill=col, width=thick)
        for idx, y in enumerate(range(offset, h - offset, step)):
            tlen = major_len if idx % 5 == 0 else minor_len
            draw.line([(x_base, y), (x_base + sign * tlen, y)], fill=col, width=thick)

    out = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    return (out, np.asarray(layer.getchannel("A"), dtype=np.float32) / 255) if return_mask else out


def _add_ink(img: Image.Image, rng: random.Random, severity: str, return_mask=False):
    w, h = img.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    palette = [(65, 35, 145), (30, 50, 130), (35, 25, 45), (20, 90, 120)]
    r, g, b = rng.choice(palette)
    n_marks = 1 if severity == "light" else rng.randint(2, 4)

    for _ in range(n_marks):
        side = rng.choice([(0.18, 0.18), (0.82, 0.18), (0.18, 0.82), (0.82, 0.82)])
        cx = (side[0] + rng.uniform(-0.12, 0.12)) * w
        cy = (side[1] + rng.uniform(-0.12, 0.12)) * h
        alpha = rng.randint(140, 200) if severity == "light" else rng.randint(185, 240)
        kind = rng.choice(["dot", "ring", "stroke"])
        if kind == "dot":
            rad = rng.uniform(0.03, 0.06) * w if severity == "light" else rng.uniform(0.05, 0.10) * w
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(r, g, b, alpha))
        elif kind == "ring":
            rad = rng.uniform(0.06, 0.11) * w
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad],
                         outline=(r, g, b, alpha), width=rng.randint(2, 4))
        else:
            dx, dy = rng.uniform(-0.15, 0.15) * w, rng.uniform(-0.15, 0.15) * h
            draw.line([(cx - dx, cy - dy), (cx + dx, cy + dy)],
                      fill=(r, g, b, alpha), width=rng.randint(3, 6))

    layer = layer.filter(ImageFilter.GaussianBlur(radius=0.8))
    out = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    return (out, np.asarray(layer.getchannel("A"), dtype=np.float32) / 255) if return_mask else out


def _add_vignette(img: Image.Image, rng: random.Random, severity: str, return_mask=False):
    w, h = img.size
    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    cx = w * (0.5 + rng.uniform(-0.04, 0.04))
    cy = h * (0.5 + rng.uniform(-0.04, 0.04))
    dist = np.sqrt(((xx - cx) / (w * 0.5)) ** 2 + ((yy - cy) / (h * 0.5)) ** 2)
    if severity == "light":
        r_start = rng.uniform(0.84, 0.96)
        r_end = r_start + rng.uniform(0.25, 0.40)
        floor = rng.uniform(0.18, 0.38)
    else:
        r_start = rng.uniform(0.70, 0.84)
        r_end = r_start + rng.uniform(0.20, 0.32)
        floor = rng.uniform(0.03, 0.14)
    t = np.clip((dist - r_start) / max(1e-6, r_end - r_start), 0.0, 1.0)
    mask = 1.0 - (1.0 - floor) * (t ** 2)
    arr = np.clip(arr * mask[..., None], 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)
    return (out, (1.0 - mask).astype(np.float32)) if return_mask else out


ARTIFACT_FNS = {
    "hair": _add_hair,
    "ruler": _add_ruler,
    "ink": _add_ink,
    "vignette": _add_vignette,
}


def add_artifacts(
    img: Image.Image,
    severity: str = "light",
    rng: random.Random | None = None,
    types: list[str] | None = None,
    *,
    return_mask: bool = False,
) -> Image.Image | tuple[Image.Image, np.ndarray]:
    """Render artifacts; optional float32 influence is NOT a lesion segmentation.

    Explicit RNG preserves historical pixels. Without one, use the seeded
    Python worker stream rather than creating an entropy-seeded RNG per image.
    """
    if severity not in ("light", "heavy"):
        raise ValueError(f"severity khong hop le: {severity}")
    if rng is None:
        rng = random
    if types is None:
        all_types = list(ARTIFACT_FNS)
        k = rng.randint(1, 2) if severity == "light" else rng.randint(2, 4)
        types = rng.sample(all_types, k)
    out = img
    influence = np.zeros((img.height, img.width), dtype=np.float32) if return_mask else None
    for t in types:
        if return_mask:
            out, current = ARTIFACT_FNS[t](out, rng, severity, return_mask=True)
            # Equivalent union, without cancelling faint float32 attenuation.
            influence += current * (1.0 - influence)
        else:
            out = ARTIFACT_FNS[t](out, rng, severity)
    return (out, influence) if return_mask else out


if __name__ == "__main__":
    dummy = Image.fromarray(np.full((224, 224, 3), 180, dtype=np.uint8))
    a1 = add_artifacts(dummy, "light", random.Random(123))
    a2 = add_artifacts(dummy, "light", random.Random(123))
    assert np.array_equal(np.asarray(a1), np.asarray(a2)), "Khong xac dinh theo seed!"
    b = add_artifacts(dummy, "heavy", random.Random(456), types=list(ARTIFACT_FNS))
    assert b.size == (224, 224) and b.mode == "RGB"
    assert not np.array_equal(np.asarray(dummy), np.asarray(b)), "Anh khong thay doi!"
    print("add_artifacts self-check PASS")
