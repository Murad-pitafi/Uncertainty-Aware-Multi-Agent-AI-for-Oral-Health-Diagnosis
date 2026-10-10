"""
Evaluation figures for the paper, from the saved out-of-fold predictions (no GPU).

  fig_model_comparison.png   AUC (four-class macro, suspicious vs not, OCA vs rest) with patient-bootstrap CIs
  fig_fold_variability.png   macro AUC of each test fold, every model
  fig_roc_per_class.png      one-vs-rest ROC per class, ensemble
  fig_pr_per_class.png       precision-recall per class, ensemble
  fig_screening_roc.png      suspicious (OPMD+OCA) vs not, every image model + ensemble
  fig_reliability.png        reliability diagrams (calibrated), baseline vs ensemble
  fig_selective.png          accuracy vs coverage when low-confidence cases are deferred
  selective_prediction.json  numbers at the self-awareness threshold (gamma = 0.7)

Usage:  python tools/paper_figures.py --root results --out paper/overleaf/figures
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_summary import CLASSES, ensemble_oof, find_runs, load_oof, pooled_metrics  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference palette (validated: scripts/validate_palette.js, light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
DASHES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2,
})

ORDER = [("metadata_logreg", "Metadata only (LR)"), ("metadata_gbm", "Metadata only (GBM)"),
         ("efficientnet_b4_cbam_380", "E0  B4, image only"), ("efficientnet_b4_cbam_meta_380", "E1  B4 + risk factors"),
         ("efficientnet_b4_cbam_meta_448", "E2  B4 + RF, 448 px"), ("convnext_tiny_cbam_meta_384", "E3  ConvNeXt-T + RF"),
         ("ensemble_meta", "Ensemble E1–E3")]


def boot_ci(d, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    groups = d.groupby("patient_hash").indices
    keys = np.array(list(groups))
    rows = [pooled_metrics(d.iloc[np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])])
            for _ in range(n_boot)]
    return pd.DataFrame(rows)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", name)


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

    # 1. model comparison: AUC on three tasks (threshold-free), one hue, ensemble emphasised
    def aucs(d):
        return {"macro": roc_auc_score(d.true.map(CLASSES.index), d[[f"p_{c}" for c in CLASSES]].values,
                                       multi_class="ovr", average="macro", labels=list(range(4))),
                "susp": roc_auc_score(d.true.isin(["OPMD", "OCA"]), d.p_OPMD + d.p_OCA),
                "oca": roc_auc_score(d.true == "OCA", d.p_OCA)}

    stats = {}
    for m, _ in models:
        d = oofs[m].reset_index(drop=True)
        rng = np.random.default_rng(0)
        groups = d.groupby("patient_hash").indices
        keys = np.array(list(groups))
        bs = pd.DataFrame([aucs(d.iloc[np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])])
                           for _ in range(args.boot)])
        pt = aucs(d)
        stats[m] = {k: (pt[k], *np.nanpercentile(bs[k], [2.5, 97.5])) for k in pt}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, (k, title) in zip(axes, [("macro", "Four-class macro AUC"), ("susp", "Suspicious vs not, AUC"),
                                     ("oca", "Oral cancer vs rest, AUC")]):
        for yi, (m, _) in zip(y, models):
            v, lo, hi = stats[m][k]
            colour = SERIES[1] if m == "ensemble_meta" else (MUTED if m.startswith("metadata") else SERIES[0])
            ax.plot([lo, hi], [yi, yi], color=colour, lw=2, solid_capstyle="round")
            ax.plot(v, yi, "o", ms=6.5, color=colour, mec="white", mew=1.5)
            ax.text(hi + 0.008, yi, f"{v:.3f}", va="center", fontsize=7, color=INK2)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(min(stats[m][k][1] for m, _ in models) - 0.02, 1.0)
    axes[0].set_yticks(y, [lab for _, lab in models])
    fig.suptitle("Pooled out-of-fold AUC, 5-fold patient-level CV (dots: estimate; bars: patient-bootstrap 95% CI)",
                 fontsize=8, color=INK2, x=0.01, ha="left", y=1.02)
    fig.tight_layout()
    save(fig, args.out, "fig_model_comparison.png")
    json.dump({m: {k: list(map(float, v)) for k, v in st.items()} for m, st in stats.items()},
              open(os.path.join(args.out, "auc_stats.json"), "w"), indent=2)

    # 2. fold variability (macro AUC per test fold)
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for yi, (m, lab) in zip(y, models):
        f = oofs[m].groupby("fold").apply(lambda g: aucs(g)["macro"], include_groups=False)
        colour = SERIES[1] if m == "ensemble_meta" else (MUTED if m.startswith("metadata") else SERIES[0])
        ax.plot(f.values, [yi] * len(f), "o", ms=6, color=colour, alpha=0.85, mec="white", mew=1)
        ax.plot([f.mean()] * 2, [yi - 0.3, yi + 0.3], color=INK, lw=1.5)
    ax.set_yticks(y, [lab for _, lab in models])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Four-class macro AUC of each test fold (vertical tick: mean)")
    save(fig, args.out, "fig_fold_variability.png")

    # 4-5. ROC and PR per class, ensemble
    P = ens[[f"p_{c}" for c in CLASSES]].values
    fig, ax = plt.subplots(figsize=(3.8, 3.5))
    for i, c in enumerate(CLASSES):
        yt = (ens.true == c).values
        fpr, tpr, _ = roc_curve(yt, P[:, i])
        ax.plot(fpr, tpr, color=SERIES[i], ls=DASHES[i], label=f"{c}  AUC {roc_auc_score(yt, P[:, i]):.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.set_xlabel("1 − specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.set_title("Ensemble: one-vs-rest ROC", fontsize=9, color=INK, loc="left")
    save(fig, args.out, "fig_roc_per_class.png")

    fig, ax = plt.subplots(figsize=(3.8, 3.5))
    for i, c in enumerate(CLASSES):
        yt = (ens.true == c).values
        pr, rc, _ = precision_recall_curve(yt, P[:, i])
        ax.plot(rc, pr, color=SERIES[i], ls=DASHES[i], label=f"{c}  AP {average_precision_score(yt, P[:, i]):.3f} (base {yt.mean():.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=7)
    ax.set_title("Ensemble: precision–recall per class", fontsize=9, color=INK, loc="left")
    save(fig, args.out, "fig_pr_per_class.png")

    # 6. screening ROC
    fig, ax = plt.subplots(figsize=(3.8, 3.5))
    screen = [m for m, _ in models if not m.startswith("metadata")]
    for i, m in enumerate(screen):
        d = oofs[m]
        yt = d.true.isin(["OPMD", "OCA"]).values
        s = (d.p_OPMD + d.p_OCA).values
        fpr, tpr, _ = roc_curve(yt, s)
        lab = dict(models)[m]
        colour = SERIES[1] if m == "ensemble_meta" else SERIES[[0, 2, 3, 4][min(i, 3)]]
        ax.plot(fpr, tpr, color=colour, ls=DASHES[i % 5], lw=2.4 if m == "ensemble_meta" else 1.6,
                label=f"{lab}  {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.set_xlabel("1 − specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=6.8, title="AUC", title_fontsize=7)
    ax.set_title("Suspicious (OPMD + OCA) vs not", fontsize=9, color=INK, loc="left")
    save(fig, args.out, "fig_screening_roc.png")

    # 7. reliability diagrams (probabilities are already temperature-scaled per fold)
    def rel(d, bins=15):
        p = d[[f"p_{c}" for c in CLASSES]].values
        conf, pred = p.max(1), np.array(CLASSES)[p.argmax(1)]
        correct = (pred == d.true.values)
        edges = np.linspace(0, 1, bins + 1)
        idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
        acc = np.array([correct[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)])
        cnt = np.bincount(idx, minlength=bins)
        cf = np.array([conf[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)])
        ece = np.nansum(cnt / len(conf) * np.abs(acc - cf))
        return edges, acc, cnt, ece

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1), sharey=True)
    for ax, (d, title, colour) in zip(axes, [(base, "E0, image only", SERIES[0]), (ens, "Ensemble E1–E3", SERIES[1])]):
        edges, acc_b, cnt, ece = rel(d)
        centers, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
        ax.bar(centers, np.nan_to_num(acc_b), width * 0.9, color=colour, alpha=0.9, label="Observed accuracy")
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfect calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Calibrated confidence")
        ax.set_title(f"{title}   ECE {ece:.3f}", fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="upper left", fontsize=7)
    save(fig, args.out, "fig_reliability.png")

    # 8. selective prediction: defer the least confident cases
    sel = {}
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    for d, lab, colour, ls in [(base, "E0, image only", SERIES[0], "--"), (ens, "Ensemble E1–E3", SERIES[1], "-")]:
        p = d[[f"p_{c}" for c in CLASSES]].values
        conf = p.max(1)
        correct = (np.array(CLASSES)[p.argmax(1)] == d.true.values)
        order = np.argsort(-conf)
        cov = np.arange(1, len(conf) + 1) / len(conf)
        acc_c = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
        ax.plot(cov, acc_c, color=colour, ls=ls, label=lab)
        keep = conf >= args.gamma
        sel[lab] = {"gamma": args.gamma, "coverage": float(keep.mean()), "accuracy_kept": float(correct[keep].mean()),
                    "accuracy_deferred": float(correct[~keep].mean()), "accuracy_all": float(correct.mean()),
                    "macro_f1_kept": float(f1_score(d.true[keep], np.array(CLASSES)[p.argmax(1)][keep], average="macro")),
                    "oca_deferred": int(((d.true == "OCA").values & ~keep).sum()),
                    "oca_total": int((d.true == "OCA").sum()),
                    "oca_kept_called_healthy": int(((d.true == "OCA").values & keep &
                                                   (np.array(CLASSES)[p.argmax(1)] == "Healthy")).sum())}
        ax.plot(keep.mean(), correct[keep].mean(), "o", ms=7, color=colour, mec="white", mew=1.5)
    e = sel["Ensemble E1–E3"]
    ax.annotate(f"γ = {args.gamma}: {e['coverage']:.0%} reported,\naccuracy {e['accuracy_kept']:.2f}",
                (e["coverage"], e["accuracy_kept"]), xytext=(0.52, 0.93), fontsize=7, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("Coverage (share of images reported, most confident first)")
    ax.set_ylabel("Accuracy on reported images")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.55, 1.0)
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, args.out, "fig_selective.png")
    json.dump(sel, open(os.path.join(args.out, "selective_prediction.json"), "w"), indent=2)
    print(json.dumps(sel, indent=2))


if __name__ == "__main__":
    main()
