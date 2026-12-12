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


# ---------------------------------------------------------------------------
# Paper figures: sized for the LNCS text width (12.2 cm) and saved as PDF + PNG.
# Colours: neutral gray = reference, blue = proposed method, orange/aqua = other
# comparisons (validated categorical slots). Every series also differs by marker,
# line style or hatch so identity never relies on colour alone.
# ---------------------------------------------------------------------------
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

PAPER_W = 4.8
C_BASE, C_PROP, C_ALT, C_THIRD = "#6b6b6b", "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
PAPER_RC = {
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "lines.linewidth": 1.6, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "pdf.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False,
}
SEEDS3 = [0, 1, 2]


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_DIR}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)


def _metric(run, name, key="macro_f1"):
    return json.load(open(f"results/{run}/metrics_{name}.json"))[key]


def _mean_std(values):
    values = np.asarray(values, float)
    return values.mean(), (values.std(ddof=1) if len(values) > 1 else 0.0)


def _read_log(run):
    rows = list(csv.DictReader(open(f"results/{run}/log.csv")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "timestamp"}


def _train_counts():
    rows = csv.DictReader(open("data/split.csv"))
    return Counter(r["label"] for r in rows if r["fold"] == "train")


def fig_method_overview():
    """Illustrative schematic of training (no data, no equations: the report has those).

    The skin images and prediction bars are hand-drawn icons, not real images or outputs.
    """
    from matplotlib.patches import Ellipse, Rectangle, Wedge
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch

    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(PAPER_W, PAPER_W * 0.42))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 100)
        ax.set_ylim(-2, 40)
        ax.set_aspect("equal")
        ax.axis("off")

        def arrow(p0, p1, color=INK2, style="-|>", lw=1.0):
            ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=7, lw=lw,
                                         color=color, shrinkA=0, shrinkB=0))

        def skin_icon(cx, cy, s, artifacts):
            x0, y0 = cx - s / 2, cy - s / 2
            frame = FancyBboxPatch((x0, y0), s, s, boxstyle="round,pad=0,rounding_size=1.2",
                                   fc="#ecc9ad", ec=INK2, lw=0.8, zorder=2)
            ax.add_patch(frame)
            parts = [Ellipse((cx + 0.3, cy), 0.56 * s, 0.44 * s, angle=20, fc="#8a5638", ec="none"),
                     Ellipse((cx + 0.8, cy + 0.3), 0.26 * s, 0.2 * s, angle=35, fc="#5b3422", ec="none")]
            if artifacts:
                parts.append(Wedge((cx, cy), 0.78 * s, 0, 360, width=0.2 * s, fc="#1e1712", ec="none"))
                for (ax0, ay0), (cx1, cy1), (ax1, ay1) in [((-.5, .25), (0, .55), (.5, .05)),
                                                          ((-.45, -.3), (-.05, .1), (.35, .5)),
                                                          ((-.2, -.5), (.15, -.1), (.5, -.25))]:
                    path = Path([(cx + ax0 * s, cy + ay0 * s), (cx + cx1 * s, cy + cy1 * s),
                                 (cx + ax1 * s, cy + ay1 * s)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
                    parts.append(PathPatch(path, fc="none", ec="#24170f", lw=0.7))
                parts.append(Rectangle((x0 + 0.12 * s, y0 + 0.06 * s), 0.55 * s, 0.13 * s,
                                       fc="#f6f3e8", ec="#7d7d7d", lw=0.4))
                for k in range(7):
                    tx = x0 + (0.17 + 0.075 * k) * s
                    parts.append(Rectangle((tx, y0 + 0.13 * s), 0.008 * s, 0.06 * s, fc="#555555", ec="none"))
                parts.append(Ellipse((x0 + 0.78 * s, y0 + 0.72 * s), 0.14 * s, 0.1 * s, fc="#5a4bb0",
                                     ec="none", alpha=0.85))
            for p in parts:
                p.set_zorder(2.5)
                ax.add_patch(p)
                p.set_clip_path(frame)

        def bars(x0, y0, w, h, probs):
            n = len(probs)
            bw = w / n
            top = int(np.argmax(probs))
            for k, p in enumerate(probs):
                ax.add_patch(Rectangle((x0 + k * bw + 0.15 * bw, y0), 0.7 * bw, h * p / max(probs),
                                       fc=C_PROP if k == top else "#c9c9c9", ec="none", zorder=2))
            ax.plot([x0, x0 + w], [y0, y0], color=INK2, lw=0.6, zorder=2)

        top, bot, s = 29.5, 9.5, 11
        # inputs
        skin_icon(8, top, s, artifacts=False)
        skin_icon(8, bot, s, artifacts=True)
        ax.text(8, top + s / 2 + 1.2, "Clean image", ha="center", va="bottom", fontsize=6.6, color=INK)
        ax.text(8, bot - s / 2 - 1.2, "With artifacts", ha="center", va="top", fontsize=6.6, color=INK)
        arrow((8, top - s / 2 - 0.4), (8, bot + s / 2 + 0.4), color=C_ALT, lw=1.2)
        ax.text(9.8, (top + bot) / 2, "add artifacts", ha="left", va="center", fontsize=6.1, color=INK)

        # one shared encoder for both views
        ax.add_patch(FancyBboxPatch((27, 3), 20, 33, boxstyle="round,pad=0,rounding_size=2",
                                    fc="#eef5fd", ec=C_PROP, lw=1.0, zorder=1))
        ax.text(37, 21.5, "DINOv2\n+ LoRA", ha="center", va="center", fontsize=7.4, color=INK,
                weight="bold", linespacing=1.3)
        ax.text(37, 14.5, "shared weights", ha="center", va="center", fontsize=6.0, color=INK2)
        arrow((14.2, top), (26.6, top))
        arrow((14.2, bot), (26.6, bot))

        # predictions (schematic bars)
        arrow((47.4, top), (53.6, top))
        arrow((47.4, bot), (53.6, bot))
        bars(54.5, top - 4, 13, 8.5, [.14, .66, .07, .04, .05, .02, .01, .01])
        bars(54.5, bot - 4, 13, 8.5, [.22, .48, .11, .06, .07, .03, .02, .01])
        arrow((61, top - 5.2), (61, bot + 5.6), color=C_PROP, style="<|-|>", lw=1.2)
        ax.text(62.8, (top + bot) / 2, "consistency\n(KL)", ha="left", va="center", fontsize=6.3,
                color=INK, linespacing=1.25)

        # supervised terms
        for y in (top, bot):
            ax.add_patch(FancyBboxPatch((80, y - 3.6), 18.5, 7.2, boxstyle="round,pad=0,rounding_size=1.2",
                                        fc="#ffffff", ec=INK2, lw=0.8))
            ax.text(89.25, y, "CE + logit adj.", ha="center", va="center", fontsize=6.4, color=INK)
            arrow((68.4, y), (79.6, y))
        _save(fig, "method_overview")


def fig_training_curves():
    groups = [("Baseline (weighted CE)", "baseline", C_BASE, "o", "--"),
              ("Proposed ($\\tau$=0.5, $\\lambda$=1)", "proposed_tau0.5", C_PROP, "s", "-")]
    panels = [("val_macro_f1", "Validation macro-F1"), ("val_recall_mel", "Validation MEL recall")]
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 3, figsize=(PAPER_W, 1.85))
        for ax, (key, title) in zip(axes[:2], panels):
            for label, cfg, col, mk, ls in groups:
                logs = [_read_log(f"{cfg}_seed{s}") for s in SEEDS3]
                ep = logs[0]["epoch"] + 1
                vals = np.stack([g[key] for g in logs])
                m, s = vals.mean(0), vals.std(0, ddof=1)
                ax.fill_between(ep, m - s, m + s, color=col, alpha=0.16, lw=0)
                ax.plot(ep, m, color=col, ls=ls, marker=mk, markersize=2.6, label=label)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_xticks([1, 5, 10, 15])
            _grid(ax)
        logs = [_read_log(f"proposed_tau0.5_seed{s}") for s in SEEDS3]
        ep = logs[0]["epoch"] + 1
        ax = axes[2]
        for key, name, col, ls in (("train_ce", "CE (both views)", C_PROP, "-"),
                                   ("train_kl", "KL (consistency)", C_ALT, "--")):
            m = np.stack([g[key] for g in logs]).mean(0)
            ax.plot(ep, m, color=col, ls=ls)
            ax.annotate(name, (ep[-1], m[-1]), xytext=(-2, 5),
                        textcoords="offset points", ha="right", fontsize=6.3, color=INK)
        ax.set_yscale("log")
        ax.set_title("Proposed: training losses")
        ax.set_xlabel("Epoch")
        ax.set_xticks([1, 5, 10, 15])
        _grid(ax)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
        fig.tight_layout(w_pad=0.8)
        _save(fig, "training_curves")


def fig_confusion_matrices():
    runs = [("Baseline", "baseline"), ("Proposed ($\\tau$=0.5, $\\lambda$=1)", "proposed_tau0.5")]
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_W, 2.45))
        for ax, (label, cfg) in zip(axes, runs):
            cm = sum(np.array(json.load(open(f"results/{cfg}_seed{s}/metrics_test_heavy.json"))
                              ["confusion_matrix"], float) for s in SEEDS3)
            norm = cm / cm.sum(1, keepdims=True)
            im = ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
            for i in range(8):
                for j in range(8):
                    v = norm[i, j]
                    if v >= 0.005:
                        ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=5.4,
                                color="#ffffff" if v > 0.55 else INK)
            f1 = _mean_std([_metric(f"{cfg}_seed{s}", "test_heavy") for s in SEEDS3])[0]
            ax.set_title(f"{label}\nheavy artifacts, macro-F1 {f1:.3f}", fontsize=7)
            ax.set_xticks(range(8))
            ax.set_yticks(range(8))
            ax.set_xticklabels(CLASSES, rotation=90, fontsize=6.3)
            ax.set_yticklabels(CLASSES, fontsize=6.3)
            ax.set_xlabel("Predicted")
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0].set_ylabel("True class")
        cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
        cbar.set_label("Row-normalised rate", fontsize=6.5)
        cbar.ax.tick_params(labelsize=6, length=2)
        cbar.outline.set_visible(False)
        _save(fig, "confusion_matrices")


def fig_per_class_f1():
    counts = _train_counts()
    order = sorted(CLASSES, key=lambda c: -counts[c])
    groups = [("Baseline", "baseline", C_BASE, None), ("Proposed ($\\tau$=0.5, $\\lambda$=1)", "proposed_tau0.5", C_PROP, None)]
    x = np.arange(len(order))
    w = 0.38
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 1, figsize=(PAPER_W, 3.0), sharex=True)
        for ax, cond, title in zip(axes, ("test_clean", "test_heavy"), ("Clean test", "Heavy-artifact test")):
            for k, (label, cfg, col, _) in enumerate(groups):
                per = np.array([[json.load(open(f"results/{cfg}_seed{s}/metrics_{cond}.json"))["per_class_f1"][c]
                                 for c in order] for s in SEEDS3])
                ax.bar(x + (k - 0.5) * (w + 0.02), per.mean(0), width=w, yerr=per.std(0, ddof=1),
                       color=col, label=label, error_kw=dict(lw=0.6, capsize=1.5, ecolor=INK2))
            ax.set_ylim(0, 1)
            ax.set_ylabel("F1")
            ax.set_title(title, loc="left")
            _grid(ax)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"{c}\n({counts[c]:,})" for c in order], fontsize=6.3)
        axes[1].set_xlabel("Class (number of training images)")
        axes[0].legend(loc="upper right", ncol=2)
        fig.tight_layout(h_pad=0.6)
        _save(fig, "per_class_f1")


def _reliability(run, cond, n_bins=15):
    labels = {r["image"]: CLASSES.index(r["label"]) for r in csv.DictReader(open("data/split.csv"))}
    rows = list(csv.DictReader(open(f"results/{run}/pred_{cond}.csv")))
    probs = np.array([[float(r[c]) for c in CLASSES] for r in rows])
    y = np.array([labels[r["image"]] for r in rows])
    probs = probs / probs.sum(1, keepdims=True)
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    acc, mid, n, ece = [], [], [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
            acc.append(correct[sel].mean())
            mid.append(conf[sel].mean())
            n.append(sel.sum())
    return np.array(mid), np.array(acc), np.array(n), ece


def fig_calibration():
    runs = [("Baseline", "baseline", C_BASE), ("Proposed ($\\tau$=0.5, $\\lambda$=1)", "proposed_tau0.5", C_PROP)]
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_W, 2.2), sharey=True)
        for ax, (label, cfg, col) in zip(axes, runs):
            mid, acc, n, ece0 = _reliability(f"{cfg}_seed0", "test_heavy")
            stored = _metric(f"{cfg}_seed0", "test_heavy", "ece")
            assert abs(ece0 - stored) < 2e-3, (cfg, ece0, stored)
            keep = n >= 20
            ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":", label="Perfect calibration")
            ax.plot(mid[keep], acc[keep], color=col, marker="o", markersize=3.2, label="Observed accuracy")
            ax.fill_between(mid[keep], acc[keep], mid[keep], color=col, alpha=0.15, lw=0)
            m, s = _mean_std([_metric(f"{cfg}_seed{s}", "test_heavy", "ece") for s in SEEDS3])
            ax.set_title(f"{label}\nheavy test, ECE {m:.3f} ± {s:.3f} (3 seeds)", fontsize=7)
            ax.set_xlabel("Confidence (max softmax)")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            _grid(ax, "both")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend(loc="upper left", fontsize=6.3)
        fig.tight_layout(w_pad=1.0)
        _save(fig, "calibration")


def fig_lambda_sensitivity():
    sweep = [(0.0, "art_no_kl", [0, 1]), (0.5, "proposed_lam0.5", [0]),
             (1.0, "proposed_lam1.0", SEEDS3), (2.0, "proposed_lam2.0", [0])]
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(3.3, 2.2))
        for cond, name, col, mk, ls in (("val_clean", "Clean val", C_PROP, "o", "-"),
                                        ("val_heavy", "Heavy val", C_ALT, "s", "--")):
            pts = [(lam, *_mean_std([_metric(f"{cfg}_seed{s}", cond) for s in seeds]), len(seeds))
                   for lam, cfg, seeds in sweep]
            lam, m, s, n = map(np.array, zip(*pts))
            ax.errorbar(lam, m, yerr=s, color=col, marker=mk, ls=ls, markersize=4, capsize=2,
                        lw=1.4, label=f"{name} ($\\tau$=1)")
            t_m, t_s = _mean_std([_metric(f"proposed_tau0.5_seed{s}", cond) for s in SEEDS3])
            ax.errorbar([1.08], [t_m], yerr=[t_s], color=col, marker="*", markersize=7, ls="none",
                        capsize=2, mfc="#ffffff", mew=1.1)
        ax.plot([], [], marker="*", color=INK2, mfc="#ffffff", ls="none", markersize=7,
                label="$\\tau$=0.5, $\\lambda$=1 (selected, n=3)")
        ax.set_xticks([lam for lam, _, _ in sweep])
        ax.set_xticklabels([f"{lam:g}\n(n={len(seeds)})" for lam, _, seeds in sweep])
        ax.set_xlabel("Consistency weight $\\lambda$ (training seeds)")
        ax.set_ylabel("Validation macro-F1")
        _grid(ax)
        ax.legend(loc="lower center", fontsize=6.0, bbox_to_anchor=(0.5, 1.0), ncol=1)
        fig.tight_layout()
        _save(fig, "lambda_sensitivity")


def fig_backbone_comparison():
    """Both backbones scored on the same 6,191 test images, artifact renderer and PAD set."""
    conds = [("test_clean", "clean", "Clean"), ("test_light", "light", "Light"),
             ("test_heavy", "heavy", "Heavy"), ("pad_clean", "pad", "PAD-UFES-20")]
    eff = {(r["run"], r["condition"]): float(r["macro_f1"])
           for r in csv.DictReader(open("results/effnet_shared_eval/summary.csv")) if r["data"] == "native"}
    series = [
        ("DINOv2 + LoRA, baseline (n=3)", lambda c: _mean_std([_metric(f"baseline_seed{s}", c[0]) for s in SEEDS3]), C_PROP, False),
        ("DINOv2 + LoRA, proposed (n=3)", lambda c: _mean_std([_metric(f"proposed_tau0.5_seed{s}", c[0]) for s in SEEDS3]), C_PROP, True),
        ("EfficientNet-B0, reference E6 (n=1)", lambda c: (eff[("E6_s42", c[1])], 0.0), C_ALT, False),
        ("EfficientNet-B0, proposed E8 (n=1)", lambda c: (eff[("E8_s42", c[1])], 0.0), C_ALT, True),
    ]
    x = np.arange(len(conds))
    w = 0.2
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(PAPER_W, 2.2))
        for k, (label, get, col, solid) in enumerate(series):
            ms = [get(c) for c in conds]
            ax.bar(x + (k - 1.5) * (w + 0.01), [m for m, _ in ms], width=w,
                   yerr=[s for _, s in ms] if any(s > 0 for _, s in ms) else None,
                   color=col if solid else "#ffffff", edgecolor=col, linewidth=0.9,
                   hatch=None if solid else "//////", label=label,
                   error_kw=dict(lw=0.6, capsize=1.5, ecolor=INK2))
        ax.set_xticks(x)
        ax.set_xticklabels([c[2] for c in conds])
        ax.set_ylabel("Macro-F1")
        ax.set_ylim(0, 0.7)
        _grid(ax)
        ax.legend(loc="upper right", ncol=2, fontsize=6.2, bbox_to_anchor=(1.0, 1.16))
        fig.tight_layout()
        _save(fig, "backbone_comparison")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fig_class_distribution()
    fig_robustness_degradation()
    fig_per_artifact_breakdown()
    copy_attention_maps()
    fig_method_overview()
    fig_training_curves()
    fig_confusion_matrices()
    fig_per_class_f1()
    fig_calibration()
    fig_lambda_sensitivity()
    fig_backbone_comparison()
    print("generated figures:", sorted(os.listdir(OUT_DIR)))


if __name__ == "__main__":
    main()
