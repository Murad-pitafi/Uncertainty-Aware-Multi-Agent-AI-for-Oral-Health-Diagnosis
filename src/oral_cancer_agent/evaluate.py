"""
Evaluates the best oral cancer checkpoint on the held-out TEST patients.

Reports what the proposal's evaluation table asks for (Section 11.6): accuracy,
precision, recall, F1 (macro and per class) and AUC-ROC, plus:
  - a screening view: suspicious (OPMD + OCA) vs not, with sensitivity/specificity
  - temperature scaling fitted on validation, ECE before/after on test
    (this is the calibrated confidence the self-awareness module will act on)

Outputs in <out-dir>/eval/:
  metrics.json, calibration.json, test_predictions.csv,
  confusion_matrix.png, roc_curves.png, reliability.png

Usage:
    python src/oral_cancer_agent/evaluate.py --raw-dir data/oral_cancer_raw
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader
from torchvision import transforms as T_

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC)
from common.calibration import expected_calibration_error, fit_temperature, reliability_plot  # noqa: E402
from common.results import save_result  # noqa: E402


def _sha256(path):
    import hashlib
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
from oral_cancer_agent.data import CLASSES, attach_metadata  # noqa: E402
from oral_cancer_agent.model import build_from_checkpoint, model_name  # noqa: E402
from oral_cancer_agent.train import OralImages, add_data_args, make_transforms, predict, prepare_data  # noqa: E402

SUSPICIOUS = [CLASSES.index("OPMD"), CLASSES.index("OCA")]


def predict_tta(model, table, tf, device, amp, batch_size, workers, tta, meta_cols=None):
    loader = DataLoader(OralImages(table, tf, meta_cols), batch_size=batch_size, num_workers=workers)
    logits, labels = predict(model, loader, device, amp)
    if tta:
        flip = type(tf)([*tf.transforms[:-2], T_.RandomHorizontalFlip(p=1.0), *tf.transforms[-2:]])
        loader = DataLoader(OralImages(table, flip, meta_cols), batch_size=batch_size, num_workers=workers)
        logits = (logits + predict(model, loader, device, amp)[0]) / 2
    return logits, labels


def plots(y, probs, cm, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "#222222")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Oral cancer agent: test confusion matrix", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    for k, name in enumerate(CLASSES):
        if len(np.unique(y == k)) == 2:
            fpr, tpr, _ = roc_curve(y == k, probs[:, k])
            ax.plot(fpr, tpr, lw=1.5, label=f"{name} (AUC {roc_auc_score(y == k, probs[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#888888")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("One-vs-rest ROC (test)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "roc_curves.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    ap.add_argument("--checkpoint", default=None, help="Defaults to <out-dir>/best.pt")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-tta", action="store_true", help="Disable horizontal-flip test-time augmentation")
    ap.add_argument("--gallery", type=int, default=6, help="Images per class in the prediction galleries (0 = none)")
    args = ap.parse_args()

    table = prepare_data(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    ck = torch.load(args.checkpoint or os.path.join(args.out_dir, "best.pt"),
                    map_location=device, weights_only=False)
    model = build_from_checkpoint(ck, len(CLASSES)).to(device)
    meta_cols = ck.get("meta_cols") or None
    if meta_cols and not all(c in table for c in meta_cols):
        table = attach_metadata(table, args.raw_dir)
    model_tag = ck.get("model_name") or model_name(ck.get("backbone", "efficientnet_b4"), len(meta_cols or []),
                                              ck.get("img_size", 380))
    _, tf = make_transforms(ck.get("img_size", 380), norm=ck.get("norm"),
                            color_constancy=bool(ck.get("color_constancy")))

    kw = dict(device=device, amp=amp, batch_size=args.batch_size, workers=args.num_workers, tta=not args.no_tta,
              meta_cols=meta_cols)
    val_logits, val_y = predict_tta(model, table[table.split == "val"], tf, **kw)
    test_tab = table[table.split == "test"].reset_index(drop=True)
    test_logits, test_y = predict_tta(model, test_tab, tf, **kw)

    T = fit_temperature(val_logits, val_y)
    raw_probs = torch.softmax(test_logits, 1).numpy()
    probs = torch.softmax(test_logits / T, 1).numpy()
    y, pred = test_y.numpy(), probs.argmax(1)

    ece_raw, bins_raw = expected_calibration_error(raw_probs, y)
    ece_cal, bins_cal = expected_calibration_error(probs, y)

    present = sorted(set(y))
    try:
        auc = roc_auc_score(y, probs[:, present] / probs[:, present].sum(1, keepdims=True),
                            multi_class="ovr", average="macro", labels=present) if len(present) > 2 else None
    except ValueError:
        auc = None
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))

    sus_true = np.isin(y, SUSPICIOUS)
    sus_pred = np.isin(pred, SUSPICIOUS)
    tp, fn = (sus_true & sus_pred).sum(), (sus_true & ~sus_pred).sum()
    tn, fp = (~sus_true & ~sus_pred).sum(), (~sus_true & sus_pred).sum()

    metrics = {
        "n_test_images": int(len(y)),
        "n_test_patients": int(test_tab.patient_id.nunique()),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "macro_auc_ovr": None if auc is None else float(auc),
        "per_class": classification_report(y, pred, labels=range(len(CLASSES)), target_names=CLASSES,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": cm.tolist(),
        "screening_suspicious_vs_not": {
            "sensitivity": float(tp / max(tp + fn, 1)),
            "specificity": float(tn / max(tn + fp, 1)),
        },
        "tta": not args.no_tta,
        "checkpoint_epoch": ck.get("epoch"),
    }
    calibration = {"temperature": T, "ece_before": ece_raw, "ece_after": ece_cal,
                   "bins_before": bins_raw, "bins_after": bins_cal}

    out = os.path.join(args.out_dir, "eval")
    os.makedirs(out, exist_ok=True)
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    json.dump(calibration, open(os.path.join(out, "calibration.json"), "w"), indent=2)
    preds = pd.DataFrame({"rel_path": test_tab.rel_path, "patient_id": test_tab.patient_id, "fold": args.fold,
                          "true": [CLASSES[i] for i in y], "pred": [CLASSES[i] for i in pred],
                          "confidence": probs.max(1)})
    for k, name in enumerate(CLASSES):
        preds[f"p_{name}"] = probs[:, k]
    preds.to_csv(os.path.join(out, "test_predictions.csv"), index=False)
    # shareable version for results/: patient IDs hashed, no file names (restricted dataset)
    import hashlib
    oof = preds.drop(columns=["rel_path", "patient_id"]).copy()
    oof.insert(0, "patient_hash", [hashlib.sha1(str(p).encode()).hexdigest()[:12] for p in preds.patient_id])
    # one-way image key so different models' predictions can be paired (McNemar, paired bootstrap)
    oof.insert(1, "image_hash", [hashlib.sha1(os.path.splitext(os.path.basename(str(r)))[0].lower().encode()).hexdigest()[:12]
                                 for r in preds.rel_path])
    oof.to_csv(os.path.join(out, "oof_predictions.csv"), index=False)
    plots(y, probs, cm, out)
    if args.gallery:
        try:
            from oral_cancer_agent.visualize import make_galleries
            make_galleries(model, test_tab, preds, tf, device, meta_cols, out, per_class=args.gallery)
        except Exception as e:  # a figure must never cost the metrics
            print(f"Gallery skipped: {type(e).__name__}: {e}")
    reliability_plot(bins_raw, bins_cal, os.path.join(out, "reliability.png"), "Oral cancer agent calibration")

    print(f"\n=== Oral cancer agent ({model_tag}): TEST set (patients never seen in training) ===")
    print(f"Images: {metrics['n_test_images']} | Patients: {metrics['n_test_patients']}")
    print(f"Accuracy:   {metrics['accuracy']:.4f}")
    print(f"Macro F1:   {metrics['macro_f1']:.4f}   (proposal target > 0.92)")
    print(f"Weighted F1:{metrics['weighted_f1']:.4f}")
    if auc is not None:
        print(f"Macro AUC:  {auc:.4f}")
    print(classification_report(y, pred, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0))
    s = metrics["screening_suspicious_vs_not"]
    print(f"Screening (OPMD+OCA vs rest): sensitivity {s['sensitivity']:.4f} | specificity {s['specificity']:.4f}")
    print(f"Calibration: T={T:.3f} | ECE {ece_raw:.4f} -> {ece_cal:.4f}")
    print(f"Saved to {out}")

    pc = metrics["per_class"]["macro avg"]
    save_result(
        "oral_cancer", model_tag,
        metrics={"accuracy": metrics["accuracy"], "precision": pc["precision"], "recall": pc["recall"],
                 "f1": metrics["macro_f1"], "f1_weighted": metrics["weighted_f1"], "auc": metrics["macro_auc_ovr"],
                 "screen_sensitivity": s["sensitivity"], "screen_specificity": s["specificity"],
                 "ece_before": ece_raw, "ece_after": ece_cal, "temperature": T,
                 "n_images": metrics["n_test_images"], "n_patients": metrics["n_test_patients"]},
        args=args,
        extra={"per_class": {c: metrics["per_class"][c] for c in CLASSES}, "meta_cols": meta_cols,
               "backbone": ck.get("backbone", "efficientnet_b4"), "img_size": ck.get("img_size", 380),
               "confusion_matrix": metrics["confusion_matrix"], "classes": CLASSES,
               # lifecycle audit (stage 2): the training recipe and the exact weights behind this result
               "train_args": ck.get("train_args"), "weights_sha256": _sha256(args.checkpoint or os.path.join(args.out_dir, "best.pt"))},
        files=[os.path.join(out, f) for f in ("confusion_matrix.png", "roc_curves.png", "reliability.png",
                                              "oof_predictions.csv")],
        eval_split=f"test_fold{args.fold}" if args.cv_folds else "test",
        notes=(f"patient-level {args.cv_folds}-fold CV, fold {args.fold}" if args.cv_folds
               else "patient-level split") + "; macro averages")


if __name__ == "__main__":
    main()
