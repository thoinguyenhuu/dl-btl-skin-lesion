# -*- coding: utf-8 -*-
"""Generate report figures from results/ and data/split.csv into report/figures/."""
import csv
import json
import os
import shutil
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
OUT_DIR = "report/figures"


def fig_class_distribution():
    rows = list(csv.DictReader(open("data/split.csv")))
    folds = {f: Counter(r["label"] for r in rows if r["fold"] == f) for f in ("train", "val", "test")}

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=180)
    x = np.arange(len(CLASSES))
    w = 0.26
    colors = ["#2b5c8f", "#5b9bd5", "#ed7d31"]
    for idx, (f, col) in enumerate(zip(("train", "val", "test"), colors)):
        vals = [folds[f][c] for c in CLASSES]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=f"{f} (n={sum(vals):,})", color=col)
        if f == "train":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v * 1.08, f"{v}", ha="center", va="bottom", fontsize=7.5)

    ax.set_yscale("log")
    ax.set_ylim(10, 28000)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Number of images (log scale)")
    ax.set_title("ISIC 2019 Class Distribution After Lesion-Grouped Split (55x Max Imbalance)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/class_distribution.png")
    plt.close(fig)


def _load_stats(cfg, seeds, fold="test", sevs=("clean", "light", "heavy")):
    out = {}
    for sev in sevs:
        runs = [json.load(open(f"results/{cfg}_seed{s}/metrics_{fold}_{sev}.json")) for s in seeds]
        out[sev] = {
            m: (float(np.mean([r[m] for r in runs])),
                float(np.std([r[m] for r in runs], ddof=1)) if len(runs) > 1 else 0.0)
            for m in ("macro_f1", "recall_mel", "balanced_accuracy")
        }
    return out


def fig_robustness_degradation():
    specs = [
        ("Baseline (weighted CE, n=3)", "baseline", [0, 1, 2], "#4d4d4d", "-", "o"),
        ("Proposed (tau=0.5, lam=1.0, n=3)", "proposed_tau0.5", [0, 1, 2], "#d62728", "-", "s"),
        ("Proposed (tau=1.0, lam=1.0, n=3)", "proposed_lam1.0", [0, 1, 2], "#1f77b4", "-", "^"),
        ("Proposed w/o LA (n=2)", "proposed_no_la", [0, 1], "#2ca02c", "--", "D"),
        ("Artifact Aug w/o KL (n=2)", "art_no_kl", [0, 1], "#ff7f0e", "--", "v"),
        ("Logit Adj Only (n=2)", "logit_adj", [0, 1], "#9467bd", ":", "x"),
    ]
    sevs = ["clean", "light", "heavy"]
    x = np.arange(len(sevs))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=180, sharex=True)
    panels = [
        ("macro_f1", "Macro-F1"),
        ("recall_mel", "MEL Recall"),
        ("balanced_accuracy", "Balanced Accuracy"),
    ]
    for ax, (metric, title) in zip(axes, panels):
        for label, cfg, seeds, col, ls, mk in specs:
            st = _load_stats(cfg, seeds, "test", sevs)
            means = [st[s][metric][0] for s in sevs]
            stds = [st[s][metric][1] for s in sevs]
            ax.errorbar(x, means, yerr=stds, label=label, color=col, linestyle=ls,
                        marker=mk, linewidth=2.0, capsize=3, markersize=6)
        ax.set_xticks(x)
        ax.set_xticklabels(["Clean", "Light Artifacts", "Heavy Artifacts"])
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Score on ISIC 2019 Test (n=6,191)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Robustness Across Artifact Severities on Official ISIC 2019 Test", y=1.01, fontsize=12)
    fig.tight_layout(rect=[0, 0.11, 1, 0.98])
    fig.savefig(f"{OUT_DIR}/robustness_degradation.png", bbox_inches="tight")
    plt.close(fig)


def fig_per_artifact_breakdown():
    models = [
        ("Baseline", "baseline_seed0", "#4d4d4d"),
        ("Proposed (tau=0.5)", "proposed_tau0.5_seed0", "#d62728"),
        ("Proposed (tau=1.0)", "proposed_lam1.0_seed0", "#1f77b4"),
        ("Only Hair Trained", "only_hair_seed0", "#ff7f0e"),
    ]
    atypes = ["hair", "ruler", "ink", "vignette"]
    x = np.arange(len(atypes))
    w = 0.2

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    for ax, metric, title in zip(axes, ["macro_f1", "recall_mel"], ["Macro-F1 (Heavy)", "MEL Recall (Heavy)"]):
        for idx, (label, run, col) in enumerate(models):
            vals = [json.load(open(f"results/{run}/metrics_test_heavy_{t}.json"))[metric] for t in atypes]
            ax.bar(x + (idx - 1.5) * w, vals, width=w, label=label, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels([t.capitalize() for t in atypes])
        ax.set_ylim(0.35, 0.78)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("ISIC 2019 Test Score (seed=0)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Per-Artifact Breakdown on ISIC 2019 Test (Heavy Severity)", y=1.01, fontsize=12)
    fig.tight_layout(rect=[0, 0.08, 1, 0.98])
    fig.savefig(f"{OUT_DIR}/per_artifact_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def copy_attention_maps():
    copies = [
        ("results/attn_compare_base_vs_prop.png", f"{OUT_DIR}/attn_compare_base_vs_prop.png"),
        ("results/baseline_seed0/attn_test_heavy.png", f"{OUT_DIR}/baseline_attn_heavy.png"),
        ("results/proposed_tau0.5_seed0/attn_test_heavy.png", f"{OUT_DIR}/proposed_attn_heavy.png"),
    ]
    for src, dst in copies:
        if os.path.exists(src):
            shutil.copy2(src, dst)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fig_class_distribution()
    fig_robustness_degradation()
    fig_per_artifact_breakdown()
    copy_attention_maps()
    print("generated figures:", sorted(os.listdir(OUT_DIR)))


if __name__ == "__main__":
    main()
