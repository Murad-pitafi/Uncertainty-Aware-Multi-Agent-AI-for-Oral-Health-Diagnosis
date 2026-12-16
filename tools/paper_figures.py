"""
Evaluation figures for the paper, from the saved out-of-fold predictions (no GPU, no images needed).

  fig_confusion.png          confusion matrices, image-only E0 vs ensemble (correct cells teal, errors coral)
  fig_model_comparison.png   AUC (four-class macro, suspicious vs not, OCA vs rest) with patient-bootstrap CIs
  fig_fold_variability.png   macro AUC of each test fold, every model
  fig_roc_per_class.png      one-vs-rest ROC per class, ensemble
  fig_pr_per_class.png       precision-recall per class, ensemble
  fig_screening_roc.png      suspicious (OPMD+OCA) vs not, every image model + ensemble
  fig_reliability.png        reliability diagrams with confidence histograms, E0 vs ensemble
  fig_selective.png          accuracy and coverage as the confidence threshold rises
  selective_prediction.json  numbers at every threshold

Usage:  python tools/paper_figures.py --root results --out paper/overleaf/figures
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score, roc_curve)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_summary import CLASSES, ensemble_oof, find_runs, load_oof  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# ---------------------------------------------------------------- style
# class colours (validated with the dataviz palette checker, light mode): healthy green, benign blue,
# OPMD amber, OCA red. Every class line also gets its own dash pattern, so colour is never the only cue.
CLASS_COL = {"Healthy": "#1baf7a", "Benign": "#2a78d6", "OPMD": "#eda100", "OCA": "#e34948"}
CLASS_DASH = {"Healthy": "-", "Benign": (0, (6, 2)), "OPMD": (0, (2, 1.5)), "OCA": (0, (6, 2, 1.5, 2))}
BASE, ENS, META = "#2a78d6", "#eb6834", "#9a9890"           # image models, ensemble, metadata-only
IMG_SHADES = ["#86b6ef", "#5598e7", "#2a78d6", "#184f95"]   # E0..E3, one-hue ramp
INK, INK2, MUTED, GRID, SURF = "#1f1f1d", "#55544f", "#9a9890", "#ebeae6", "#ffffff"
TEAL = LinearSegmentedColormap.from_list("teal", ["#f2fbf8", "#a8e3cf", "#3fae8c", "#0f6b55"])
CORAL = LinearSegmentedColormap.from_list("coral", ["#fff6f2", "#fbc3ab", "#ee7a52", "#b93a1c"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 8, "axes.labelsize": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
    "legend.fontsize": 8, "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "text.color": INK,
})

ORDER = [("metadata_logreg", "Metadata only (LR)"), ("metadata_gbm", "Metadata only (GBM)"),
         ("efficientnet_b4_cbam_380", "E0  EfficientNet-B4, image only"),
         ("efficientnet_b4_cbam_meta_380", "E1  E0 + risk factors"),
         ("efficientnet_b4_cbam_meta_448", "E2  E1 at 448 px"),
         ("convnext_tiny_cbam_meta_384", "E3  ConvNeXt-T + risk factors"),
         ("ensemble_meta", "Ensemble E1–E3")]


def colour_of(m):
    if m == "ensemble_meta":
        return ENS
    if m.startswith("metadata"):
        return META
    keys = [k for k, _ in ORDER if k.startswith(("efficientnet", "convnext"))]
    return IMG_SHADES[keys.index(m)] if m in keys else BASE


def panel(ax, letter):
    ax.text(-0.13, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK, va="bottom")


def save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", name)


def probs(d):
    return d[[f"p_{c}" for c in CLASSES]].values


def aucs(d):
    return {"macro": roc_auc_score(d.true.map(CLASSES.index), probs(d), multi_class="ovr", average="macro",
                                   labels=list(range(4))),
            "susp": roc_auc_score(d.true.isin(["OPMD", "OCA"]), d.p_OPMD + d.p_OCA),
            "oca": roc_auc_score(d.true == "OCA", d.p_OCA)}


def boot(d, n, fn, seed=0):
    rng = np.random.default_rng(seed)
    groups = d.groupby("patient_hash").indices
    keys = np.array(list(groups))
    return pd.DataFrame([fn(d.iloc[np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])])
                         for _ in range(n)])


# ---------------------------------------------------------------- figures
def fig_confusion(base, ens, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for ax, (d, title, letter) in zip(axes, [(base, "E0, image only", "a"), (ens, "Ensemble E1–E3", "b")]):
        cm = confusion_matrix(d.true, d.pred, labels=CLASSES)
        rate = cm / cm.sum(1, keepdims=True)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(3.5, -0.5)
        ax.grid(False)
        for i in range(4):
            for j in range(4):
                cmap = TEAL if i == j else CORAL
                level = rate[i, j] if i == j else min(rate[i, j] / 0.45, 1.0)  # errors on their own scale
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=cmap(0.08 + 0.92 * level),
                                           lw=0, joinstyle="round"))
                dark = level > 0.55
                ax.text(j, i - 0.09, f"{rate[i, j] * 100:.0f}%", ha="center", va="center", fontsize=10.5,
                        fontweight="bold", color="white" if dark else INK)
                ax.text(j, i + 0.22, f"n = {cm[i, j]}", ha="center", va="center", fontsize=7,
                        color="white" if dark else INK2)
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), [f"{c}\n({n})" for c, n in zip(CLASSES, cm.sum(1))])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("Predicted class")
        if letter == "a":
            ax.set_ylabel("True class (images)")
        ax.set_title(title)
        panel(ax, letter)
    fig.text(0.5, -0.04, "Diagonal (teal): correctly classified, as % of the true class.   "
             "Off-diagonal (coral): errors, darker = more frequent.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig_confusion.png")


def fig_model_comparison(oofs, models, n_boot, out):
    stats = {}
    for m, _ in models:
        d = oofs[m].reset_index(drop=True)
        pt, bs = aucs(d), boot(d, n_boot, aucs)
        stats[m] = {k: (pt[k], *np.nanpercentile(bs[k], [2.5, 97.5])) for k in pt}
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.4), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, (k, title), letter in zip(axes, [("macro", "Four-class macro AUC"), ("susp", "Suspicious vs not"),
                                             ("oca", "Oral cancer vs rest")], "abc"):
        for yi, (m, _) in zip(y, models):
            v, lo, hi = stats[m][k]
            c = colour_of(m)
            ax.plot([lo, hi], [yi, yi], color=c, lw=3, solid_capstyle="round", alpha=0.45)
            ax.plot(v, yi, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
            ax.text(hi + 0.01, yi, f"{v:.3f}", va="center", fontsize=7.5, color=INK2)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(min(stats[m][k][1] for m, _ in models) - 0.02, 1.0)
        ax.set_xlabel("AUC (95% CI)")
        panel(ax, letter)
    axes[0].set_yticks(y, [lab for _, lab in models])
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig_model_comparison.png")
    return stats


def fig_fold_variability(oofs, models, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    y = np.arange(len(models))[::-1]
    for yi, (m, _) in zip(y, models):
        f = oofs[m].groupby("fold").apply(lambda g: aucs(g)["macro"], include_groups=False)
        c = colour_of(m)
        ax.plot([f.min(), f.max()], [yi, yi], color=c, lw=6, alpha=0.18, solid_capstyle="round")
        ax.plot(f.values, [yi] * len(f), "o", ms=6.5, color=c, mec="white", mew=1, zorder=3)
        ax.plot([f.mean()] * 2, [yi - 0.28, yi + 0.28], color=INK, lw=1.6, zorder=4)
    ax.set_yticks(y, [lab for _, lab in models])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Four-class macro AUC of each test fold (bar: mean)")
    save(fig, out, "fig_fold_variability.png")


def fig_roc_pr(ens, out):
    P = probs(ens)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    ax = axes[0]
    for i, c in enumerate(CLASSES):
        yt = (ens.true == c).values
        fpr, tpr, _ = roc_curve(yt, P[:, i])
        ax.plot(fpr, tpr, color=CLASS_COL[c], ls=CLASS_DASH[c], label=f"{c}   {roc_auc_score(yt, P[:, i]):.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01))
    ax.set_aspect("equal")
    ax.legend(loc="lower right", title="AUC", title_fontsize=8)
    ax.set_title("ROC, one class vs rest")
    panel(ax, "a")
    ax = axes[1]
    for i, c in enumerate(CLASSES):
        yt = (ens.true == c).values
        pr, rc, _ = precision_recall_curve(yt, P[:, i])
        ax.plot(rc, pr, color=CLASS_COL[c], ls=CLASS_DASH[c],
                label=f"{c}   {average_precision_score(yt, P[:, i]):.3f} ({yt.mean():.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    ax.set_aspect("equal")
    ax.legend(loc="lower left", title="AP (prevalence)", title_fontsize=8)
    ax.set_title("Precision–recall")
    panel(ax, "b")
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig_roc_pr.png")


def fig_screening(oofs, models, out):
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    for m, lab in models:
        if m.startswith("metadata"):
            continue
        d = oofs[m]
        fpr, tpr, _ = roc_curve(d.true.isin(["OPMD", "OCA"]), d.p_OPMD + d.p_OCA)
        is_ens = m == "ensemble_meta"
        ax.plot(fpr, tpr, color=colour_of(m), lw=2.6 if is_ens else 1.5, ls="-" if is_ens else (0, (4, 1.5)),
                zorder=3 if is_ens else 2, label=f"{lab.split('  ')[0]}   {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01))
    ax.set_aspect("equal")
    ax.legend(loc="lower right", title="AUC", title_fontsize=8)
    ax.set_title("Suspicious (OPMD + OCA) vs not")
    save(fig, out, "fig_screening_roc.png")


def fig_reliability(base, ens, out):
    def rel(d, bins=15):
        p = probs(d)
        conf = p.max(1)
        ok = np.array(CLASSES)[p.argmax(1)] == d.true.values
        edges = np.linspace(0, 1, bins + 1)
        idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
        acc = np.array([ok[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)])
        cf = np.array([conf[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)])
        cnt = np.bincount(idx, minlength=bins)
        ece = np.nansum(cnt / len(conf) * np.abs(acc - cf))
        return edges, acc, cf, cnt, ece

    fig = plt.figure(figsize=(8.6, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], hspace=0.08, wspace=0.25)
    for col, (d, title, c, letter) in enumerate([(base, "E0, image only", BASE, "a"),
                                                  (ens, "Ensemble E1–E3", ENS, "b")]):
        edges, acc, cf, cnt, ece = rel(d)
        centers, w = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
        ax = fig.add_subplot(gs[0, col])
        ax.bar(centers, np.nan_to_num(acc), w * 0.88, color=c, alpha=0.85, label="Observed accuracy")
        gap = np.nan_to_num(cf) - np.nan_to_num(acc)
        ax.bar(centers, gap, w * 0.88, bottom=np.nan_to_num(acc), color="none", edgecolor=INK2, hatch="////",
               lw=0.6, label="Gap to confidence")
        ax.plot([0, 1], [0, 1], color=INK, lw=1, ls="--", label="Perfect calibration")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_xticklabels([])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{title}    ECE {ece:.3f}")
        if col == 0:
            ax.set_ylabel("Accuracy")
            ax.legend(loc="upper left", fontsize=7.5)
        panel(ax, letter)
        hx = fig.add_subplot(gs[1, col])
        hx.bar(centers, cnt / cnt.sum(), w * 0.88, color=MUTED)
        hx.set(xlim=(0, 1), xlabel="Calibrated confidence")
        hx.grid(axis="x", visible=False)
        if col == 0:
            hx.set_ylabel("Share")
    save(fig, out, "fig_reliability.png")


def fig_selective(base, ens, gamma, out):
    gs = np.round(np.arange(0.30, 0.96, 0.01), 2)
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for d, lab, c, ls in [(base, "E0, image only", BASE, (0, (4, 1.5))), (ens, "Ensemble E1–E3", ENS, "-")]:
        p = probs(d)
        conf = p.max(1)
        pred = np.array(CLASSES)[p.argmax(1)]
        ok = pred == d.true.values
        cov = np.array([(conf >= g).mean() for g in gs])
        acc = np.array([ok[conf >= g].mean() if (conf >= g).any() else np.nan for g in gs])
        dacc = np.array([ok[conf < g].mean() if (conf < g).sum() >= 50 else np.nan for g in gs])  # skip tiny groups
        axes[0].plot(gs, acc, color=c, ls=ls, label=f"{lab}: reported")
        axes[0].plot(gs, dacc, color=c, ls=ls, lw=1.2, alpha=0.55, label=f"{lab}: deferred")
        axes[1].plot(gs, cov, color=c, ls=ls, label=lab)
        k = conf >= gamma
        res[lab] = {"gamma": gamma, "coverage": float(k.mean()), "accuracy_kept": float(ok[k].mean()),
                    "accuracy_deferred": float(ok[~k].mean()),
                    "macro_f1_kept": float(f1_score(d.true[k], pred[k], average="macro")),
                    "by_threshold": {f"{g:.2f}": {"coverage": float(cv), "accuracy": float(a)}
                                     for g, cv, a in zip(gs, cov, acc) if abs(g * 10 - round(g * 10)) < 1e-9}}
    for ax, letter in zip(axes, "ab"):
        ax.axvline(gamma, color=INK2, lw=1, ls=":")
        ax.set_xlabel("Confidence threshold γ")
        ax.set_xlim(0.3, 0.95)
        panel(ax, letter)
    for ax in axes:
        ax.text(gamma + 0.008, 0.985, f"γ = {gamma}", transform=ax.get_xaxis_transform(), fontsize=7.5,
                color=INK2, va="top")
    axes[0].set(ylabel="Accuracy", ylim=(0.3, 1.0), title="Accuracy of reported and deferred images")
    axes[1].set(ylabel="Share of images reported", ylim=(0, 1.02), title="Coverage")
    axes[1].legend(loc="lower left", fontsize=7.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.06), handlelength=2.6)
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig_selective.png")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="paper/overleaf/figures")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--gamma", type=float, default=0.7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    runs = find_runs(args.root)
    oofs = {m: load_oof(r) for m, r in runs.items()}
    members = [m for m in sorted(oofs) if re.search(r"_cbam_meta_\d+$", m)]
    oofs["ensemble_meta"] = ensemble_oof([oofs[m] for m in members])
    models = [(m, lab) for m, lab in ORDER if m in oofs and oofs[m] is not None]
    ens, base = oofs["ensemble_meta"], oofs["efficientnet_b4_cbam_380"]

    fig_confusion(base, ens, args.out)
    stats = fig_model_comparison(oofs, models, args.boot, args.out)
    fig_fold_variability(oofs, models, args.out)
    fig_roc_pr(ens, args.out)
    fig_screening(oofs, models, args.out)
    fig_reliability(base, ens, args.out)
    sel = fig_selective(base, ens, args.gamma, args.out)
    json.dump({m: {k: list(map(float, v)) for k, v in st.items()} for m, st in stats.items()},
              open(os.path.join(args.out, "auc_stats.json"), "w"), indent=2)
    json.dump(sel, open(os.path.join(args.out, "selective_prediction.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
