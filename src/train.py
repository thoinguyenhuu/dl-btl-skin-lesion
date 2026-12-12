# -*- coding: utf-8 -*-
"""Train DINOv2 ViT-S + LoRA tren ISIC 2019: baseline, proposed, va cac ablation.

Ho tro du cau hinh thi nghiem:
- Baseline (weighted CE):           --weighted_ce
- Proposed (art + KL + LA):         --art_prob 1.0 --art_sev mixed --lam 1.0 --tau 1.0
- Chi artifact aug (khong KL):      --art_prob 0.5 --art_sev mixed --lam 0.0 --tau 1.0  (hoac --two_view)
- Chi logit adjustment:             --tau 1.0
- De xuat bo logit adjustment:      --weighted_ce --art_prob 1.0 --art_sev mixed --lam 1.0 --tau 0.0
- Focal loss:                       --focal_gamma 2.0
- Mot loai artifact:                --art_types hair

Luat bat di bat dich:
- Prior va class weights CHI tinh tren train.
- Chon checkpoint theo val macro-F1. Khong bao gio doc fold test.
- Suy luan va val dung logits goc (khong cong log_prior).
"""
import argparse
import csv
import math
import hashlib
import importlib.metadata
import json
import os
import random
import sys
import time
from collections import Counter

from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from artifacts import ARTIFACT_FNS, add_artifacts
from consistency import compute_consistency, compute_decoupled_consistency

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--data", type=str, default="data/isic2019_256/train-image/image")
    p.add_argument("--split", type=str, default="data/split.csv")
    p.add_argument("--out", type=str, default="results")

    # Loss & method flags
    p.add_argument("--reliable", action="store_true", help="weight consistency by detached true-label probability")
    p.add_argument("--patch_weight", type=float, default=0.0)
    p.add_argument("--accumulate", type=int, default=1, help="microbatches per optimizer update")
    p.add_argument("--val_batch", type=int, default=128)
    p.add_argument("--tau", type=float, default=0.0, help="logit adjustment strength (1.0 cho proposed)")
    p.add_argument("--lam", type=float, default=0.0, help="consistency KL weight (0.5..2.0)")
    p.add_argument("--consistency", choices=["kl", "dkd"], default="kl")
    p.add_argument("--dkd_alpha", type=float, default=1.)
    p.add_argument("--dkd_beta", type=float, default=1.)
    p.add_argument("--dkd_temperature", type=float, default=1.)
    p.add_argument("--weighted_ce", action="store_true", help="dung inverse-freq class weights trong CE")
    p.add_argument("--weight_pow", type=float, default=0.5, help="so mu class weight (0.5=sqrt, 1.0=full)")
    p.add_argument("--focal_gamma", type=float, default=0.0, help=">0 de dung focal loss thay CE thuong")

    # Artifact flags
    p.add_argument("--art_prob", type=float, default=0.0, help="xac suat chen artifact (0..1)")
    p.add_argument("--art_sev", choices=["light", "heavy", "mixed"], default="mixed")
    p.add_argument("--art_types", nargs="*", default=None, help="subset trong hair/ruler/ink/vignette")
    p.add_argument("--two_view", action="store_true",
                   help="khi lam=0 va art_prob>0: forward ca 2 view (clean+dirty) nhu proposed")

    # LoRA config
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_targets", nargs="+", default=["qkv"])
    # Runtime / test helpers
    p.add_argument("--bf16", action="store_true", help="dung bfloat16 autocast (nhanh gap ~2x tren L4)")
    p.add_argument("--fp16", action="store_true", help="CUDA fp16 autocast with gradient scaling")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no_pretrained", action="store_true", help="khong tai weights (de test logic)")
    p.add_argument("--max_steps", type=int, default=0, help=">0 chi chay toi da N batch/epoch (test)")
    args = p.parse_args(argv)
    if min(args.epochs, args.batch, args.val_batch, args.accumulate) <= 0 or args.max_steps < 0 or args.workers < 0:
        p.error("epochs/batch/val_batch/accumulate must be positive; max_steps/workers nonnegative")
    if min(args.tau, args.lam, args.patch_weight, args.focal_gamma) < 0 or not 0 <= args.art_prob <= 1:
        p.error("loss weights must be nonnegative and art_prob within [0,1]")
    if args.lr <= 0 or args.wd < 0:
        p.error("lr must be positive and wd nonnegative")
    if args.art_types is not None and (not args.art_types or set(args.art_types) - ARTIFACT_FNS.keys()):
        p.error("art_types must be a nonempty subset of hair/ruler/ink/vignette")
    if (args.reliable or args.lam > 0 or args.patch_weight > 0) and args.art_prob == 0:
        p.error("consistency requires art_prob > 0")
    if args.bf16 and args.fp16:
        p.error("choose bf16 or fp16, not both")
    if args.accumulate > 1 and args.weighted_ce:
        p.error("weighted CE uses class-weight-normalized means; use accumulate=1")
    if (not all(math.isfinite(v) for v in (args.dkd_alpha, args.dkd_beta, args.dkd_temperature)) or
            min(args.dkd_alpha, args.dkd_beta) < 0 or args.dkd_temperature <= 0):
        p.error("DKD weights must be finite/nonnegative and temperature finite/positive")
    if args.consistency == "dkd" and (args.lam <= 0 or args.reliable or args.patch_weight > 0):
        p.error("DKD requires lam > 0 and does not combine with reliable/patch flags in this pilot")
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        p.error("run_name must be a single directory name")
    return args


class TrainISIC(Dataset):
    """Dataset train: cat crop 224x224 truoc, roi moi chen artifact tren cung crop do."""

    def __init__(self, items, root, art_prob=0.0, art_sev="mixed", art_types=None,
                 two_view=False, return_mask=False):
        self.items = items
        self.root = root
        self.art_prob = art_prob
        self.art_sev = art_sev
        self.art_types = art_types
        self.two_view = two_view
        self.return_mask = return_mask
        self.geom_tfm = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        ])
        self.norm_tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        with Image.open(os.path.join(self.root, r["image"] + ".jpg")) as image:
            crop = self.geom_tfm(image.convert("RGB"))
        y = CLASSES.index(r["label"])
        apply_art = self.art_prob > 0 and random.random() < self.art_prob
        influence = torch.zeros((224, 224)) if self.return_mask else torch.empty(0)
        crop_d = crop
        if apply_art:
            sev = random.choice(["light", "heavy"]) if self.art_sev == "mixed" else self.art_sev
            rendered = add_artifacts(crop, severity=sev, types=self.art_types, return_mask=self.return_mask)
            if self.return_mask:
                crop_d, mask = rendered
                influence = torch.from_numpy(mask)
            else:
                crop_d = rendered
        if self.two_view:
            clean = self.norm_tfm(crop)
            dirty = self.norm_tfm(crop_d) if apply_art else clean
            return clean, dirty, apply_art, y, influence
        x = self.norm_tfm(crop_d)
        return x, x, False, y, influence


class ValISIC(Dataset):
    def __init__(self, items, root):
        self.items = items
        self.root = root
        self.tfm = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        img = Image.open(os.path.join(self.root, r["image"] + ".jpg")).convert("RGB")
        return self.tfm(img), CLASSES.index(r["label"])


def compute_ce(logits, y, weight=None, focal_gamma=0.0):
    if focal_gamma > 0.0:
        logp = F.log_softmax(logits, dim=1)
        p = logp.exp()
        nll = F.nll_loss(logp, y, weight=weight, reduction="none")
        pt = p.gather(1, y[:, None]).squeeze(1)
        return (((1.0 - pt) ** focal_gamma) * nll).mean()
    return F.cross_entropy(logits, y, weight=weight)


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def accumulation_window_samples(step, num_steps, batch, total_samples, accumulate):
    """Normalize a partial accumulation window by actual sample count."""
    start = (step // accumulate) * accumulate
    end = min(start + accumulate, num_steps)
    return min(total_samples, end * batch) - start * batch


def forward_with_tokens(model, images, return_tokens=False):
    if not return_tokens:
        return model(images), None
    # The base model contains PEFT-injected LoRA and modules_to_save head.
    base = model.get_base_model()
    features = base.forward_features(images)
    logits = base.forward_head(features)
    tokens = features[:, base.num_prefix_tokens:]
    expected = (images.shape[-2] // 14) * (images.shape[-1] // 14)
    if tokens.shape[1] != expected:
        raise ValueError(f"Unexpected DINOv2 patch grid: {tokens.shape}")
    return logits, tokens


def adapter_state(model, full=False):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if full or "lora" in k or "head" in k or "modules_to_save" in k}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.out) / args.run_name
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite run: {run_dir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.fp16 and device != "cuda":
        raise ValueError("fp16 requires CUDA")
    if args.bf16 and (device != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 requires CUDA hardware support; T4 should use fp16")
    use_two_view = args.two_view or args.lam > 0 or args.patch_weight > 0 or args.reliable
    use_patch = args.patch_weight > 0
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    with open(args.split, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    train_rows = [r for r in rows if r["fold"] == "train"]
    val_rows = [r for r in rows if r["fold"] == "val"]
    if not train_rows or not val_rows:
        raise ValueError("Nonempty train and val folds required")
    cnt = Counter(r["label"] for r in train_rows)
    if any(cnt[c] == 0 for c in CLASSES):
        raise ValueError("Every class must be present in train for log priors")
    freq = torch.tensor([cnt[c] for c in CLASSES], dtype=torch.float64)
    log_prior = (args.tau * torch.log(freq / freq.sum())).float().to(device)
    ce_weight = None
    if args.weighted_ce:
        w = (freq.sum() / freq).pow(args.weight_pow)
        ce_weight = (w / w.mean()).float().to(device)
    print(f"[{args.run_name}] train={len(train_rows)} val={len(val_rows)} device={device}", flush=True)

    import timm
    from peft import LoraConfig, get_peft_model
    base = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=not args.no_pretrained,
                             num_classes=len(CLASSES), img_size=224)
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                     target_modules=args.lora_targets, modules_to_save=["head"])
    model = get_peft_model(base, cfg).to(device)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        TrainISIC(train_rows, args.data, art_prob=args.art_prob, art_sev=args.art_sev,
                  art_types=args.art_types, two_view=use_two_view, return_mask=use_patch),
        batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=False,
        pin_memory=device == "cuda", persistent_workers=args.workers > 0,
        worker_init_fn=worker_init_fn, generator=generator)
    val_loader = DataLoader(
        ValISIC(val_rows, args.data), batch_size=args.val_batch, shuffle=False,
        num_workers=args.workers, pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    num_steps = min(args.max_steps, len(train_loader)) if args.max_steps else len(train_loader)
    steps_per_epoch = math.ceil(num_steps / args.accumulate)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps_per_epoch * args.epochs, pct_start=0.1)
    dtype = torch.float16 if args.fp16 else torch.bfloat16
    amp_enabled = args.fp16 or args.bf16
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    provenance = {
        "schema": "rasc-v2", "args": vars(args), "classes": CLASSES,
        "train_counts": dict(cnt), "split_sha256": file_sha256(args.split),
        "source_sha256": {p.name: file_sha256(p) for p in Path(__file__).parent.glob("*.py")},
        "preprocessing": {"resize": 256, "crop": 224, "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "model": "vit_small_patch14_dinov2.lvd142m", "pretrained": not args.no_pretrained,
        "env": {"python": sys.version, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                **{name: importlib.metadata.version(name)
                   for name in ("torch", "torchvision", "timm", "peft", "numpy", "Pillow", "scikit-learn")}}}
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    best_f1, best_epoch, updates = -1., -1, 0
    start_time = time.time()
    consistency_field = "train_dkd" if args.consistency == "dkd" else "train_kl"
    fields = ["epoch", "train_loss", "train_ce", consistency_field, "train_patch", "val_loss",
              "val_macro_f1", "val_bal_acc", "val_recall_mel", "lr", "epoch_time_s",
              "optimizer_updates", "visibility"] + [f"reliability_{c}" for c in CLASSES] + [
                  f"patch_impact_{level}" for level in ("low", "medium", "high")]
    with open(run_dir / "log.csv", "w", newline="") as logf:
        writer = csv.DictWriter(logf, fields)
        writer.writeheader()
        for epoch in range(args.epochs):
            model.train()
            t0 = time.time()
            totals = np.zeros(4, dtype=np.float64)
            rel_sum = torch.zeros(len(CLASSES), device=device)
            rel_count = torch.zeros_like(rel_sum)
            visibility_sum, dirty_count, seen = 0., 0, 0
            impact_sum = torch.zeros(3, device=device)
            impact_count = torch.zeros_like(impact_sum)
            opt.zero_grad(set_to_none=True)
            for step, (xc, xd, has_art_cpu, yb, influence) in enumerate(train_loader):
                if step >= num_steps:
                    break
                xc, yb = xc.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                has_art = has_art_cpu.to(device)
                with torch.amp.autocast(device_type=device, dtype=dtype, enabled=amp_enabled):
                    logits, clean_tokens = forward_with_tokens(model, xc, use_patch)
                    ce_c = compute_ce(logits.float() + log_prior, yb, ce_weight, args.focal_gamma)
                    ce_d = logits.float().sum() * 0
                    kl, patch = ce_d, ce_d
                    if use_two_view and has_art_cpu.any():
                        logits_d, dirty_tokens = forward_with_tokens(
                            model, xd[has_art_cpu].to(device, non_blocking=True), use_patch)
                        frac = has_art.float().mean()
                        ce_d = frac * compute_ce(logits_d.float() + log_prior, yb[has_art], ce_weight, args.focal_gamma)
                        if args.consistency == "dkd":
                            terms_dkd = compute_decoupled_consistency(
                                logits[has_art], logits_d, yb[has_art],
                                alpha=args.dkd_alpha, beta=args.dkd_beta, temperature=args.dkd_temperature)
                            kl = frac * terms_dkd["loss"]
                        elif args.lam > 0 or use_patch or args.reliable:
                            mask = influence[has_art_cpu].to(device, non_blocking=True) if use_patch else None
                            terms = compute_consistency(
                                logits[has_art], logits_d, yb[has_art], reliable=args.reliable,
                                clean_tokens=clean_tokens[has_art] if use_patch else None,
                                dirty_tokens=dirty_tokens, influence=mask)
                            kl, patch = frac * terms["global_kl"], frac * terms["patch_cosine"]
                            labels_dirty = yb[has_art]
                            rel_sum.scatter_add_(0, labels_dirty, terms["reliability"])
                            rel_count.scatter_add_(0, labels_dirty, torch.ones_like(terms["reliability"]))
                            if use_patch:
                                visibility_sum += (1-mask).mean((1, 2)).sum().item()
                                dirty_count += len(labels_dirty)
                                impact = 1 - terms["visible_fraction"]
                                bins = torch.bucketize(impact, impact.new_tensor([.1, .3]))
                                impact_sum.scatter_add_(0, bins, terms["patch_per_image"])
                                impact_count.scatter_add_(0, bins, torch.ones_like(impact))
                    ce = ce_c + ce_d
                    loss = ce + args.lam * kl + args.patch_weight * patch
                window_samples = accumulation_window_samples(
                    step, num_steps, args.batch, len(train_rows), args.accumulate)
                scaler.scale(loss * len(yb) / window_samples).backward()
                if (step+1) % args.accumulate == 0 or step+1 == num_steps:
                    old_scale = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        sched.step()
                        updates += 1
                    opt.zero_grad(set_to_none=True)
                totals += np.array([loss.item(), ce.item(), kl.item(), patch.item()]) * len(yb)
                seen += len(yb)

            model.eval()
            vp, vy, val_ce = [], [], 0.
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device, dtype=dtype, enabled=amp_enabled):
                        logits = model(xb)
                    logits = logits.float()
                    val_ce += F.cross_entropy(logits, yb, reduction="sum").item()
                    vp.append(logits.softmax(1).cpu())
                    vy.append(yb.cpu())
            probs, truth = torch.cat(vp).numpy(), torch.cat(vy).numpy()
            pred = probs.argmax(1)
            f1 = f1_score(truth, pred, labels=list(range(8)), average="macro", zero_division=0)
            bal_acc = balanced_accuracy_score(truth, pred)
            recall_mel = float((pred[truth == 0] == 0).mean()) if (truth == 0).any() else None
            dt = time.time() - t0
            row = dict(zip(("train_loss", "train_ce", consistency_field, "train_patch"), totals/seen))
            row.update(epoch=epoch, val_loss=val_ce/len(val_rows), val_macro_f1=f1, val_bal_acc=bal_acc,
                       val_recall_mel=recall_mel, lr=sched.get_last_lr()[0], epoch_time_s=dt,
                       optimizer_updates=updates, visibility=visibility_sum/dirty_count if dirty_count else None)
            row.update({f"reliability_{c}": rel_sum[i].item()/rel_count[i].item()
                        if rel_count[i].item() else None for i, c in enumerate(CLASSES)})
            row.update({f"patch_impact_{level}": impact_sum[i].item()/impact_count[i].item()
                        if impact_count[i].item() else None for i, level in enumerate(("low", "medium", "high"))})
            writer.writerow(row)
            logf.flush()
            print(f"ep {epoch:02d} | loss {totals[0]/seen:.4f} | clean val F1 {f1:.6f} | {dt:.1f}s", flush=True)
            if not np.isfinite(totals).all() or not np.isfinite(probs).all():
                raise FloatingPointError("Nonfinite training loss or validation probabilities")
            if f1 > best_f1:
                best_f1, best_epoch = float(f1), epoch
                checkpoint = {**provenance, "state": adapter_state(model, args.no_pretrained),
                              "best_f1": best_f1, "best_epoch": best_epoch, "optimizer_updates": updates,
                              "epoch_time_min": (time.time()-start_time)/60/(epoch+1)}
                torch.save(checkpoint, run_dir / "best.pt.tmp")
                os.replace(run_dir / "best.pt.tmp", run_dir / "best.pt")
                with open(run_dir / "pred_val_clean.csv", "w", newline="") as stream:
                    out = csv.writer(stream)
                    out.writerow(["image"] + CLASSES)
                    out.writerows([r["image"]] + [f"{p:.9g}" for p in pr] for r, pr in zip(val_rows, probs))
    summary = {"completed": True, "epochs_completed": args.epochs, "best_epoch": best_epoch,
               "best_f1": best_f1, "elapsed_seconds": time.time()-start_time, "optimizer_updates": updates,
               "peak_vram_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
