# -*- coding: utf-8 -*-
"""Tong hop ket qua nhieu seed (mean +/- std) tu cac file metrics_<fold>_<sev>.json.

Cach dung:
    python scripts/aggregate_results.py --runs_dir results --fold val
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="results")
    ap.add_argument("--fold", default="val", choices=["val", "test", "pad"])
    args = ap.parse_args()

    sevs = ["clean"] if args.fold == "pad" else ["clean", "light", "heavy"]
    grouped = defaultdict(lambda: defaultdict(list))

    for run_path in sorted(glob.glob(os.path.join(args.runs_dir, "*"))):
        if not os.path.isdir(run_path):
            continue
        name = os.path.basename(run_path)
        if name.startswith("_"):
            continue
        # Tach ten cau hinh va seed (vd: baseline_seed0 -> baseline)
        base = name.rsplit("_seed", 1)[0] if "_seed" in name else name
        for sev in sevs:
            mp = os.path.join(run_path, f"metrics_{args.fold}_{sev}.json")
            if os.path.exists(mp):
                grouped[base][sev].append((name, json.load(open(mp))))

    metrics = ["macro_f1", "recall_mel", "balanced_accuracy", "ece", "mean_auroc"]
    for sev in sevs:
        print(f"\n=== FOLD={args.fold} | SEVERITY={sev} ===")
        hdr = f"{'config':<24} {'n':>2}  " + "  ".join(f"{m:>15}" for m in metrics)
        print(hdr)
        print("-" * len(hdr))
        for cfg in sorted(grouped):
            items = grouped[cfg].get(sev, [])
            if not items:
                continue
            cols = []
            for m in metrics:
                vals = [d[m] for _, d in items]
                if len(vals) == 1:
                    cols.append(f"{vals[0]:>15.4f}")
                else:
                    cols.append(f"{np.mean(vals):.4f}+/-{np.std(vals, ddof=1):.4f}")
            print(f"{cfg:<24} {len(items):>2}  " + "  ".join(cols))


if __name__ == "__main__":
    main()
