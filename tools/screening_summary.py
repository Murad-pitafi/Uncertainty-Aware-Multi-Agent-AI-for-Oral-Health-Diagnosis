"""
Clinical screening view of the oral cancer agent, from the saved out-of-fold predictions.

Three binary tasks, each scored from the calibrated four-class probabilities (no retraining):
  suspicious vs not   score = p(OPMD) + p(OCA)      (refer for specialist review)
  OCA vs rest         score = p(OCA)
  any lesion vs healthy  score = 1 - p(Healthy)
For each: AUC, and sensitivity/specificity/accuracy at the fixed, pre-specified threshold 0.5
(no threshold is tuned on test data). 95% CIs from a patient-level bootstrap.

Models: every CNN with CV results plus the image + metadata ensemble.

Outputs: results/paper/oral_cancer_screening.(md|tex), results/paper/oral_cancer_screening_roc.png
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_summary import ensemble_oof, find_runs, load_oof, write  # noqa: E402

try:
    from collect_results import MODEL_NAMES
except Exception:  # pragma: no cover
    MODEL_NAMES = {}

TASKS = [("Suspicious (OPMD+OCA) vs not", lambda d: d.true.isin(["OPMD", "OCA"]), lambda d: d.p_OPMD + d.p_OCA),
         ("OCA vs rest", lambda d: d.true == "OCA", lambda d: d.p_OCA),
         ("Any lesion vs healthy", lambda d: d.true != "Healthy", lambda d: 1 - d.p_Healthy)]


def scores(d, label, score):
    y, s = label(d).values, score(d).values
    p = s >= 0.5
    return {"auc": roc_auc_score(y, s), "sens": (p & y).sum() / max(y.sum(), 1),
            "spec": (~p & ~y).sum() / max((~y).sum(), 1), "acc": (p == y).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    found = find_runs(args.root)
    oofs = {m: load_oof(r) for m, r in found.items() if not m.startswith("metadata_")}
    oofs = {m: o for m, o in oofs.items() if o is not None}
    members = [m for m in sorted(oofs) if re.search(r"_cbam_meta_\d+$", m)]
    if len(members) >= 2:
        oofs["ensemble_meta"] = ensemble_oof([oofs[m] for m in members])

    rng = np.random.default_rng(0)
    rows, rocs = [], {}
    for m, d in oofs.items():
        d = d.reset_index(drop=True)
        groups = d.groupby("patient_hash").indices
        keys = np.array(list(groups))
        boots = [d.iloc[np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])] for _ in range(args.boot)]
        name = MODEL_NAMES.get(m, m) if hasattr(MODEL_NAMES, "get") else m
        for task, label, score in TASKS:
            pt = scores(d, label, score)
            bs = pd.DataFrame([scores(b, label, score) for b in boots])
            ci = {k: np.percentile(bs[k], [2.5, 97.5]) for k in pt}
            rows.append([name, task] + [f"{pt[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]" for k in ("auc", "sens", "spec", "acc")])
            if task.startswith("Suspicious"):
                rocs[name] = roc_curve(label(d).values, score(d).values)[:2] + (pt["auc"],)
    df = pd.DataFrame(rows, columns=["Model", "Task", "AUC [95% CI]", "Sensitivity", "Specificity", "Accuracy"])
    out = os.path.join(args.root, "paper")
    os.makedirs(out, exist_ok=True)
    write(df, "oral_cancer_screening", out,
          "Oral cancer agent as a screening tool: binary tasks scored from the calibrated four-class probabilities, "
          "pooled out-of-fold predictions, fixed threshold 0.5, patient-bootstrap 95\\% CIs")
    print(df.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name, (fpr, tpr, auc) in rocs.items():
        ax.plot(fpr, tpr, lw=1.4, label=f"{name} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#888888")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("Suspicious (OPMD + OCA) vs not: pooled out-of-fold ROC", fontsize=9)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "oral_cancer_screening_roc.png"), dpi=220)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
