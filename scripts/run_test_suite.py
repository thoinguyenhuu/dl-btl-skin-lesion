# -*- coding: utf-8 -*-
"""Chay danh gia MOT LAN DUY NHAT tren tap Test ISIC (clean, light, heavy), PAD-UFES-20,
phan tich tung loai artifact va attention map cho toan bo checkpoint trong runs_dir.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from analyze_attention import print_top_confusions
from evaluate import CLASSES

def run(cmd):
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="results")
    ap.add_argument("--code_dir", default="src")
    ap.add_argument("--split", default="data/split.csv")
    ap.add_argument("--test_data", default="/content/isic256_test")
    ap.add_argument("--pad_dir", default="/content/pad_ufes_20/images")
    ap.add_argument("--pad_csv", default="/content/pad_ufes_20/metadata.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()

    bf = ["--bf16"] if args.bf16 else []
    ckpts = sorted(glob.glob(os.path.join(args.runs_dir, "*", "best.pt")))
    print(f"Tim thay {len(ckpts)} checkpoint trong {args.runs_dir}")

    for ckpt in ckpts:
        rdir = os.path.dirname(ckpt)
        name = os.path.basename(rdir)
        if name.startswith("_"):
            continue

        # 1) ISIC Test (clean, light, heavy)
        need_test = any(
            not os.path.exists(os.path.join(rdir, f"metrics_test_{s}.json"))
            for s in ("clean", "light", "heavy")
        )
        if need_test:
            run([
                sys.executable, f"{args.code_dir}/eval_ckpt.py",
                "--ckpt", ckpt, "--fold", "test",
                "--split", args.split, "--data", args.test_data,
                "--severities", "clean", "light", "heavy",
                "--workers", str(args.workers), *bf,
            ])

        # 2) PAD-UFES-20
        if not os.path.exists(os.path.join(rdir, "metrics_pad_clean.json")):
            run([
                sys.executable, f"{args.code_dir}/eval_ckpt.py",
                "--ckpt", ckpt, "--fold", "pad",
                "--pad_dir", args.pad_dir, "--pad_csv", args.pad_csv,
                "--workers", str(args.workers), *bf,
            ])

    # 3) Phan tich rieng tung loai artifact (heavy) cho cac mo hinh tieu bieu
    per_art_models = ["baseline_seed0", "proposed_tau0.5_seed0", "proposed_lam1.0_seed0",
                      "proposed_no_la_seed0", "only_hair_seed0"]
    for model_name in per_art_models:
        ckpt = os.path.join(args.runs_dir, model_name, "best.pt")
        if not os.path.exists(ckpt):
            continue
        for atype in ["hair", "ruler", "ink", "vignette"]:
            out_json = os.path.join(args.runs_dir, model_name, f"metrics_test_heavy_{atype}.json")
            if not os.path.exists(out_json):
                run([
                    sys.executable, f"{args.code_dir}/eval_ckpt.py",
                    "--ckpt", ckpt, "--fold", "test",
                    "--split", args.split, "--data", args.test_data,
                    "--severities", "heavy", "--art_types", atype,
                    "--workers", str(args.workers), *bf,
                ])

    print("\n=== PER-ARTIFACT HEAVY (TEST) ===")
    for model_name in per_art_models:
        parts = []
        for atype in ["hair", "ruler", "ink", "vignette"]:
            p = os.path.join(args.runs_dir, model_name, f"metrics_test_heavy_{atype}.json")
            if os.path.exists(p):
                d = json.load(open(p))
                parts.append(f"{atype}: F1={d['macro_f1']:.4f}/recMEL={d['recall_mel']:.4f}")
        if parts:
            print(f"{model_name:<24} " + " | ".join(parts))

    # 4) Attention map & bang loi theo lop cho baseline vs proposed
    for model_name in ["baseline_seed0", "proposed_tau0.5_seed0", "proposed_lam1.0_seed0", "proposed_no_la_seed0"]:
        rdir = os.path.join(args.runs_dir, model_name)
        ckpt = os.path.join(rdir, "best.pt")
        pred_clean = os.path.join(rdir, "pred_test_clean.csv")
        if os.path.exists(ckpt) and os.path.exists(pred_clean):
            run([
                sys.executable, f"{args.code_dir}/analyze_attention.py",
                "--ckpt", ckpt, "--pred_csv", pred_clean,
                "--split", args.split, "--fold", "test",
                "--data", args.test_data, "--out_dir", rdir,
                "--severity", "heavy", "--n_cases", "6",
            ])
            m = json.load(open(os.path.join(rdir, "metrics_test_clean.json")))
            print(f"\n[{model_name} - TEST CLEAN]")
            print_top_confusions(m["confusion_matrix"], CLASSES, top_k=8)

    # 5) Tong hop ket qua
    for fold in ["val", "test", "pad"]:
        run([sys.executable, os.path.join(ROOT, "scripts", "aggregate_results.py"),
             "--runs_dir", args.runs_dir, "--fold", fold])


if __name__ == "__main__":
    main()
