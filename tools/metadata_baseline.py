"""
Metadata-only baseline for the oral cancer agent (ablation; CPU, about a minute).

Uses only the five patient-level inputs the image model may fuse with:
age, sex, smoking, betel-quid chewing, alcohol. No image. Same patient-level folds as the
CNN (same table, same seed), so its out-of-fold predictions can be paired with the CNN's.

Why it matters for the paper: if metadata alone already separates the classes well, part
of what the fused model gains may be cohort structure (e.g. healthy volunteers being
younger non-smokers) rather than better lesion recognition. Reporting this baseline next
to image-only and image + metadata makes that visible.

Models: L2 logistic regression (standardised inputs, balanced class weights) and
histogram gradient boosting (balanced sample weights). Train = train + val patients of
each fold (no early stopping is needed), test = that fold's patients.

Usage:
    python tools/metadata_baseline.py --cv-folds 5
"""
import argparse
import hashlib
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from common.results import save_result  # noqa: E402
from oral_cancer_agent.data import (CLASSES, META_COLS, attach_metadata, load_prepared,  # noqa: E402
                                    normalise_label, patient_kfold_split, patientwise_key_column,
                                    patient_from_image_names, refresh_patient_ids)


def table_from_csvs(raw_dir):
    """Fallback when no image cache is present: rows straight from Imagewise_Data.csv."""
    iw = pd.read_csv(os.path.join(raw_dir, "Imagewise_Data.csv"))
    pw = pd.read_csv(os.path.join(raw_dir, "Patientwise_Data.csv"))
    key = patientwise_key_column(pw)
    img_col = max(iw.columns, key=lambda c: patient_from_image_names(iw[c], pw[key]).notna().mean())
    label_col = "Category" if "Category" in iw else max(
        (c for c in iw.columns if c != img_col), key=lambda c: iw[c].map(normalise_label).notna().mean())
    t = pd.DataFrame({"rel_path": iw[img_col].astype(str), "label": iw[label_col].map(normalise_label),
                      "patient_id": patient_from_image_names(iw[img_col], pw[key]).values})
    t = t.dropna().reset_index(drop=True)
    t["label_idx"] = t["label"].map(CLASSES.index)
    print(f"CSV-only table: {len(t)} images, {t.patient_id.nunique()} patients (image column {img_col!r}, "
          f"label column {label_col!r})")
    return t


def metrics_for(y, probs):
    from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
    pred = probs.argmax(1)
    sus_t, sus_p = np.isin(y, [2, 3]), np.isin(pred, [2, 3])
    try:
        auc = roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=list(range(4)))
    except ValueError:
        auc = None
    return pred, {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average="macro", zero_division=0),
        "recall": recall_score(y, pred, average="macro", zero_division=0),
        "f1": f1_score(y, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        "auc": auc,
        "screen_sensitivity": (sus_t & sus_p).sum() / max(sus_t.sum(), 1),
        "screen_specificity": (~sus_t & ~sus_p).sum() / max((~sus_t).sum(), 1),
        "n_images": len(y),
    }, classification_report(y, pred, labels=range(4), target_names=CLASSES, output_dict=True, zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/oral_cancer_raw")
    ap.add_argument("--cache-dir", default="data/oral_cancer_cache")
    ap.add_argument("--cache-size", type=int, default=512)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_sample_weight

    table = load_prepared(args.cache_dir, args.cache_size)
    if table is not None:
        table = refresh_patient_ids(table, args.raw_dir)
    else:
        print("No image cache found; building the table from the CSVs (folds may differ slightly from the CNN's).")
        table = table_from_csvs(args.raw_dir)
    table = attach_metadata(table, args.raw_dir)

    models = {
        "metadata_logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000)),
        "metadata_gbm": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                               random_state=args.seed),
    }
    for name, make in models.items():
        print(f"\n=== {name} ===")
        for k in range(args.cv_folds):
            t = patient_kfold_split(table, args.cv_folds, k, args.val_frac, args.seed)
            tr, te = t[t.split != "test"], t[t.split == "test"].reset_index(drop=True)
            clf = make()
            Xtr, ytr = tr[META_COLS].values, tr.label_idx.values
            if name == "metadata_gbm":
                clf.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
            else:
                clf.fit(Xtr, ytr)
            probs = np.zeros((len(te), len(CLASSES)))
            probs[:, clf.classes_] = clf.predict_proba(te[META_COLS].values)
            y = te.label_idx.values
            pred, m, report = metrics_for(y, probs)
            m["n_patients"] = te.patient_id.nunique()
            print(f"fold {k + 1}: macro-F1 {m['f1']:.3f} | AUC {m['auc'] if m['auc'] is None else round(m['auc'], 3)} "
                  f"| acc {m['accuracy']:.3f}")

            oof = pd.DataFrame({
                "patient_hash": [hashlib.sha1(str(p).encode()).hexdigest()[:12] for p in te.patient_id],
                "image_hash": [hashlib.sha1(os.path.splitext(os.path.basename(str(r)))[0].lower().encode())
                               .hexdigest()[:12] for r in te.rel_path],
                "fold": k, "true": [CLASSES[i] for i in y], "pred": [CLASSES[i] for i in pred],
                "confidence": probs.max(1)})
            for j, c in enumerate(CLASSES):
                oof[f"p_{c}"] = probs[:, j]
            tmp = os.path.join(tempfile.mkdtemp(), "oof_predictions.csv")
            oof.to_csv(tmp, index=False)
            save_result("oral_cancer", name, metrics=m, args=args,
                        extra={"per_class": {c: report[c] for c in CLASSES}, "inputs": META_COLS},
                        files=[tmp], eval_split=f"test_fold{k}",
                        notes=f"metadata-only baseline, patient-level {args.cv_folds}-fold CV, fold {k}")


if __name__ == "__main__":
    main()
