"""
Summarises K-fold cross-validation for the oral cancer agent, for every model variant
found, in the form a Q1 journal expects.

Per model (files suffixed with the model name):
  1. Per-fold table: accuracy, macro precision/recall/F1, macro AUC, screening
     sensitivity/specificity, ECE; mean ± SD and a 95% t-interval (df = K - 1).
  2. Pooled out-of-fold (OOF) results: every image predicted once, by the model that never
     saw its patient. 95% CIs from a patient-level (cluster) bootstrap.
  3. Per-class table and pooled confusion matrix.

Across models:
  4. oral_cancer_cv_comparison: one row per model (pooled OOF with CIs, fold mean ± SD).
  4b. ensemble_meta: the pre-specified ensemble (mean calibrated probabilities of every
     image + metadata CNN), summarised like a model.
  5. oral_cancer_cv_paired: each model against the reference (image-only EfficientNet-B4):
     paired patient-bootstrap CI of the difference in macro-F1 and AUC, and an exact
     McNemar test on per-image correctness. Only images predicted by both are paired.

Inputs: results/oral_cancer/<model>/<run>/result.json with eval_split "test_fold<k>"
plus the oof_predictions.csv saved next to it. The latest run of each fold is used.

Usage:
    python tools/cv_summary.py
    python tools/cv_summary.py --models efficientnet_b4_cbam_380 efficientnet_b4_cbam_meta_380
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

CLASSES = ["Healthy", "Benign", "OPMD", "OCA"]
SUSPICIOUS = {"OPMD", "OCA"}
REFERENCE_ORDER = ["efficientnet_b4_cbam_380"]
# runs under this legacy name used file-name patient groups (850 'patients'), not the real
# 714; they are left out unless asked for by name with --models
LEGACY = {"efficientnet_b4_cbam"}


def pooled_metrics(df):
    y = df["true"].map(CLASSES.index).values
    p = df["pred"].map(CLASSES.index).values
    probs = df[[f"p_{c}" for c in CLASSES]].values
    sus_t = df["true"].isin(SUSPICIOUS).values
    sus_p = df["pred"].isin(SUSPICIOUS).values
    out = {
        "accuracy": accuracy_score(y, p),
        "precision": precision_score(y, p, average="macro", zero_division=0),
        "recall": recall_score(y, p, average="macro", zero_division=0),
        "f1": f1_score(y, p, average="macro", zero_division=0),
        "sensitivity": (sus_t & sus_p).sum() / max(sus_t.sum(), 1),
        "specificity": (~sus_t & ~sus_p).sum() / max((~sus_t).sum(), 1),
    }
    try:
        out["auc"] = roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=list(range(len(CLASSES))))
    except ValueError:
        out["auc"] = np.nan
    return out


def cluster_bootstrap(df, n_boot, seed=0):
    """Resample PATIENTS with replacement (all their images come along)."""
    rng = np.random.default_rng(seed)
    groups = df.groupby("patient_hash").indices
    keys = np.array(list(groups))
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([groups[k] for k in pick])
        draws.append(pooled_metrics(df.iloc[idx]))
    return pd.DataFrame(draws)


def t_ci(values, level=0.95):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    h = stats.t.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return max(0.0, v.mean() - h), min(1.0, v.mean() + h)  # metrics live in [0, 1]


def mcnemar_exact(a_correct, b_correct):
    """Exact (binomial) McNemar test on paired correctness. Returns (b01, b10, p)."""
    b01 = int((a_correct & ~b_correct).sum())
    b10 = int((~a_correct & b_correct).sum())
    n = b01 + b10
    p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(b01, b10), n, 0.5))
    return b01, b10, p


def write(df, name, out_dir, caption):
    md = "**" + caption + "**\n\n| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    md += "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in df.values.tolist()) + "\n"
    open(os.path.join(out_dir, f"{name}.md"), "w", encoding="utf-8").write(md)
    tex = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}",
           "\\begin{tabular}{l" + "c" * (len(df.columns) - 1) + "}", "\\toprule",
           " & ".join(df.columns).replace("%", "\\%").replace("_", "\\_") + " \\\\", "\\midrule"]
    tex += [" & ".join(str(x) for x in r).replace("±", "$\\pm$").replace("%", "\\%").replace("_", "\\_") + " \\\\"
            for r in df.values.tolist()]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(out_dir, f"{name}.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")


def find_runs(root, models=None):
    """{model: {fold: (result, run_dir)}} using the latest run per fold."""
    found = {}
    for path in glob.glob(os.path.join(root, "oral_cancer", "*", "*", "result.json")):
        r = json.load(open(path))
        m = r.get("model")
        if (models and m not in models) or (not models and m in LEGACY):
            continue
        if str(r.get("eval_split", "")).startswith("test_fold"):
            k = int(r["eval_split"].replace("test_fold", ""))
            runs = found.setdefault(m, {})
            if k not in runs or r["timestamp_utc"] > runs[k][0]["timestamp_utc"]:
                runs[k] = (r, os.path.dirname(path))
    return found


def load_oof(runs):
    oof = []
    for k in sorted(runs):
        p = os.path.join(runs[k][1], "oof_predictions.csv")
        if os.path.exists(p):
            oof.append(pd.read_csv(p).assign(fold=k))
    return pd.concat(oof, ignore_index=True) if oof else None


def summarise_model(model, runs, out_dir, n_boot, pretty, oof=None):
    folds = sorted(runs)
    tag = f"oral_cancer_cv_{model}"
    keys = [("accuracy", "Acc"), ("precision", "Prec"), ("recall", "Rec"), ("f1", "Macro-F1"), ("auc", "AUC"),
            ("screen_sensitivity", "Sens."), ("screen_specificity", "Spec."), ("ece_after", "ECE")]
    rows = []
    for k in folds:
        m = runs[k][0]["metrics"]
        rows.append([f"Fold {k + 1}", int(m.get("n_images", 0))] +
                    [f"{(m.get(key) if m.get(key) is not None else np.nan):.3f}" for key, _ in keys])
    vals = {key: [runs[k][0]["metrics"].get(key) for k in folds] for key, _ in keys}
    vals = {k: [np.nan if x is None else x for x in v] for k, v in vals.items()}
    rows.append(["Mean ± SD", ""] + [f"{np.nanmean(vals[key]):.3f} ± {np.nanstd(vals[key], ddof=1):.3f}"
                                     if len(folds) > 1 else f"{np.nanmean(vals[key]):.3f}" for key, _ in keys])
    rows.append(["95% CI", ""] + ["[{:.3f}, {:.3f}]".format(*t_ci(vals[key])) for key, _ in keys])
    folds_df = pd.DataFrame(rows, columns=["Fold", "n"] + [lab for _, lab in keys])
    write(folds_df, f"{tag}_folds", out_dir,
          f"{pretty}: {len(folds)}-fold patient-level cross-validation (test fold of each split)")
    print(f"\n===== {pretty} ({model}) =====")
    print(folds_df.to_string(index=False))

    summary = {"model": model, "pretty": pretty, "folds": len(folds),
               "f1_mean": np.nanmean(vals["f1"]), "f1_sd": np.nanstd(vals["f1"], ddof=1) if len(folds) > 1 else np.nan}
    oof = load_oof(runs) if oof is None else oof
    if oof is None:
        print("No oof_predictions.csv files; pooled results skipped.")
        return summary, None
    point = pooled_metrics(oof)
    boot = cluster_bootstrap(oof, n_boot)
    ci = {k: (np.nanpercentile(boot[k], 2.5), np.nanpercentile(boot[k], 97.5)) for k in point}
    labels = [("accuracy", "Accuracy"), ("precision", "Macro precision"), ("recall", "Macro recall"),
              ("f1", "Macro-F1"), ("auc", "Macro AUC (OvR)"), ("sensitivity", "Screening sensitivity (OPMD+OCA)"),
              ("specificity", "Screening specificity")]
    pooled = pd.DataFrame([[lab, f"{point[k]:.3f}", f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]"] for k, lab in labels],
                          columns=["Metric", "Pooled OOF", "95% CI (patient bootstrap)"])
    write(pooled, f"{tag}_pooled", out_dir,
          f"{pretty}: pooled out-of-fold results, {len(oof)} images, {oof.patient_hash.nunique()} patients, "
          f"{n_boot} patient-level bootstrap resamples")
    print("\n" + pooled.to_string(index=False))

    y = oof["true"].map(CLASSES.index).values
    p = oof["pred"].map(CLASSES.index).values
    pc = pd.DataFrame({
        "Class": CLASSES,
        "Precision": [f"{v:.3f}" for v in precision_score(y, p, average=None, labels=range(4), zero_division=0)],
        "Recall": [f"{v:.3f}" for v in recall_score(y, p, average=None, labels=range(4), zero_division=0)],
        "F1": [f"{v:.3f}" for v in f1_score(y, p, average=None, labels=range(4), zero_division=0)],
        "Images": [int((y == i).sum()) for i in range(4)],
    })
    write(pc, f"{tag}_per_class", out_dir, f"{pretty}: per-class pooled out-of-fold results")
    print("\n" + pc.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y, p, labels=range(4))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "#222222")
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{pretty}\npooled out-of-fold ({len(folds)}-fold CV)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{tag}_confusion.png"), dpi=200)
    plt.close(fig)

    summary.update({k: point[k] for k in point})
    summary.update({f"{k}_ci": ci[k] for k in ci})
    summary.update({"n_images": len(oof), "n_patients": oof.patient_hash.nunique()})
    return summary, oof


def paired(ref_name, ref, other_name, other, n_boot, seed=0):
    if "image_hash" not in ref or "image_hash" not in other:
        return None
    a = ref.drop_duplicates("image_hash").set_index("image_hash")
    b = other.drop_duplicates("image_hash").set_index("image_hash")
    common = a.index.intersection(b.index)
    if len(common) < 50:
        return None
    a, b = a.loc[common].reset_index(), b.loc[common].reset_index()
    ca, cb = (a.true == a.pred).values, (b.true == b.pred).values
    b01, b10, p = mcnemar_exact(ca, cb)
    rng = np.random.default_rng(seed)
    groups = a.groupby("patient_hash").indices
    keys = np.array(list(groups))
    d_f1, d_auc = [], []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        ma, mb = pooled_metrics(a.iloc[idx]), pooled_metrics(b.iloc[idx])
        d_f1.append(mb["f1"] - ma["f1"])
        d_auc.append(mb["auc"] - ma["auc"])
    pa, pb = pooled_metrics(a), pooled_metrics(b)
    return {"n": len(common), "d_f1": pb["f1"] - pa["f1"], "d_f1_ci": np.nanpercentile(d_f1, [2.5, 97.5]),
            "p_f1": 2 * min(np.mean(np.array(d_f1) <= 0), np.mean(np.array(d_f1) >= 0)),
            "d_auc": pb["auc"] - pa["auc"], "d_auc_ci": np.nanpercentile(d_auc, [2.5, 97.5]),
            "ref_only_correct": b01, "other_only_correct": b10, "p_mcnemar": p}


def ensemble_oof(frames):
    """Average class probabilities over models, on the images every model predicted."""
    cols = [f"p_{c}" for c in CLASSES]
    base = frames[0].drop_duplicates("image_hash").set_index("image_hash")
    common = base.index
    for f in frames[1:]:
        common = common.intersection(f["image_hash"])
    if len(common) < 50:
        return None
    probs = sum(f.drop_duplicates("image_hash").set_index("image_hash").loc[common, cols].values for f in frames)
    probs = probs / len(frames)
    out = base.loc[common, ["patient_hash", "fold", "true"]].reset_index()
    for j, c in enumerate(cols):
        out[c] = probs[:, j]
    out["pred"] = [CLASSES[i] for i in probs.argmax(1)]
    out["confidence"] = probs.max(1)
    return out


def fold_metrics(g):
    m = pooled_metrics(g)
    return {"accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
            "auc": m["auc"], "screen_sensitivity": m["sensitivity"], "screen_specificity": m["specificity"],
            "ece_after": None, "n_images": len(g)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--models", nargs="*", default=None, help="Default: every model with CV results")
    ap.add_argument("--reference", default=None, help="Baseline for paired tests (default: image-only B4)")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    import re
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from collect_results import MODEL_NAMES
    except Exception:
        MODEL_NAMES = {}

    found = find_runs(args.root, args.models)
    if not found:
        raise SystemExit("No cross-validation results (eval_split test_fold<k>) found.")
    out_dir = os.path.join(args.root, "paper")
    os.makedirs(out_dir, exist_ok=True)

    summaries, oofs = [], {}
    for model in sorted(found):
        pretty = MODEL_NAMES.get(model, model) if hasattr(MODEL_NAMES, "get") else model
        s, oof = summarise_model(model, found[model], out_dir, args.boot, pretty)
        summaries.append(s)
        if oof is not None:
            oofs[model] = oof

    # Pre-specified ensemble: average calibrated probabilities of every image + metadata CNN.
    # Each image is still predicted only by models that never saw its patient.
    members = [m for m in sorted(oofs) if re.search(r"_cbam_meta_\d+$", m)]
    if len(members) >= 2 and not args.models:
        ens = ensemble_oof([oofs[m] for m in members])
        if ens is not None:
            fake = {k: ({"metrics": fold_metrics(g)}, None) for k, g in ens.groupby("fold")}
            s, oof = summarise_model("ensemble_meta", fake, out_dir, args.boot,
                                     f"Ensemble of {len(members)} image + metadata models", oof=ens)
            s["members"] = members
            summaries.append(s)
            oofs["ensemble_meta"] = oof
            print("Ensemble members: " + ", ".join(members))

    # 4. comparison across models
    def fmt(s, k):
        if k not in s:
            return "–"
        lo, hi = s[f"{k}_ci"]
        return f"{s[k]:.3f} [{lo:.3f}, {hi:.3f}]"
    comp = pd.DataFrame([[s["pretty"], s["folds"], s.get("n_patients", "–"),
                          f"{s['f1_mean']:.3f} ± {s['f1_sd']:.3f}" if s["folds"] > 1 else f"{s['f1_mean']:.3f}",
                          fmt(s, "f1"), fmt(s, "auc"), fmt(s, "accuracy"), fmt(s, "sensitivity"), fmt(s, "specificity")]
                         for s in summaries],
                        columns=["Model", "Folds", "Patients", "Macro-F1 (fold mean ± SD)", "Macro-F1 pooled [95% CI]",
                                 "AUC pooled [95% CI]", "Accuracy pooled [95% CI]", "Screening sens. [95% CI]",
                                 "Screening spec. [95% CI]"])
    write(comp, "oral_cancer_cv_comparison", out_dir,
          "Oral cancer agent: model comparison, patient-level cross-validation, pooled out-of-fold predictions "
          "with patient-bootstrap 95% CIs")
    print("\n===== Comparison =====\n" + comp.to_string(index=False))

    # 5. paired tests against the reference
    ref = args.reference or next((m for m in REFERENCE_ORDER if m in oofs), None) or next(
        (m for m in sorted(oofs) if re.match(r"^efficientnet_b4_cbam_\d+$", m)), None)
    rows = []
    if ref in oofs:
        for m in oofs:
            if m == ref:
                continue
            r = paired(ref, oofs[ref], m, oofs[m], args.boot)
            if r is None:
                continue
            pretty = MODEL_NAMES.get(m, m) if hasattr(MODEL_NAMES, "get") else m
            rows.append([pretty, r["n"], f"{r['d_f1']:+.3f} [{r['d_f1_ci'][0]:+.3f}, {r['d_f1_ci'][1]:+.3f}]",
                         f"{r['p_f1']:.3f}", f"{r['d_auc']:+.3f} [{r['d_auc_ci'][0]:+.3f}, {r['d_auc_ci'][1]:+.3f}]",
                         f"{r['other_only_correct']} / {r['ref_only_correct']}", f"{r['p_mcnemar']:.4f}"])
    if rows:
        pr = pd.DataFrame(rows, columns=["Model vs reference", "Paired images", "ΔMacro-F1 [95% CI]",
                                         "p (bootstrap)", "ΔAUC [95% CI]", "Discordant (model / ref right)",
                                         "p (McNemar)"])
        ref_pretty = MODEL_NAMES.get(ref, ref) if hasattr(MODEL_NAMES, "get") else ref
        write(pr, "oral_cancer_cv_paired", out_dir,
              f"Paired comparison with {ref_pretty} on identical out-of-fold images (patient-level paired "
              f"bootstrap, {args.boot} resamples; exact McNemar test on per-image correctness)")
        print("\n===== Paired vs " + str(ref) + " =====\n" + pr.to_string(index=False))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
