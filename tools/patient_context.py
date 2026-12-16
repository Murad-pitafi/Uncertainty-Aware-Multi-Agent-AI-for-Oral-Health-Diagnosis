"""
Patient context: classify each photograph using the agent's output for that photograph AND for the
patient's other photographs (all photographs of a patient are taken at the same visit).

Two versions, both evaluated on the same patient folds as the agent:
  * one-parameter: log p(photo) + alpha * mean log p(other photos); alpha chosen on the four other folds
  * stacked: multinomial logistic regression on the photo's log-probabilities, the mean and maximum over the
    patient's other photographs and the number of photographs, fitted on the four other folds' out-of-fold
    predictions (standard stacking)

    python tools/patient_context.py [--model dinov2_b_lora_meta_448]
    -> results/paper/v13/patient_context.json, results/oral_cancer/<model>_ctx/oof_predictions.csv
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score, roc_curve

C = ["Healthy", "Benign", "OPMD", "OCA"]
P = [f"p_{c}" for c in C]


def load(model):
    fs = glob.glob(f"results/oral_cancer/{model}/*/oof_predictions.csv")
    return pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("image_hash").reset_index(drop=True)


def context_features(d):
    L = np.log(d[P].values.clip(1e-6))
    g = d.groupby("patient_hash")
    n = g[P[0]].transform("size").values
    S = np.stack([g[c].transform(lambda s: np.log(s.clip(1e-6)).sum()).values for c in P], 1)
    O = np.where((n > 1)[:, None], (S - L) / np.maximum(n - 1, 1)[:, None], 0.0)
    # max over the OTHER photographs (log scale); a single photograph gets the floor value
    MX = np.full_like(L, np.log(1e-6))
    for _, idx in g.indices.items():
        if len(idx) > 1:
            for j in idx:
                others = [k for k in idx if k != j]
                MX[j] = L[others].max(0)
    X = np.hstack([L, O, MX, np.log(n)[:, None], (n == 1)[:, None].astype(float)])
    return L, O, X


def metrics(y, prob):
    pr = prob.argmax(1)
    return dict(accuracy=float((pr == y).mean()), precision=float(precision_score(y, pr, average="macro")),
                recall=float(recall_score(y, pr, average="macro")),
                auc=float(roc_auc_score(y, prob, multi_class="ovr")),
                oca_recall=float(((pr == 3) & (y == 3)).sum() / (y == 3).sum()),
                per_class_recall=[float(((pr == i) & (y == i)).sum() / (y == i).sum()) for i in range(4)],
                per_class_precision=[float(((pr == i) & (y == i)).sum() / max(1, (pr == i).sum())) for i in range(4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov2_b_lora_meta_448")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    d = load(a.model)
    y = d.true.map(C.index).values
    L, O, X = context_features(d)
    folds = sorted(d.fold.unique())

    # one-parameter version
    grid = np.round(np.arange(0, 1.01, 0.05), 2)
    p1 = np.zeros((len(d), 4)); alphas = []
    for f in folds:
        tr, te = (d.fold != f).values, (d.fold == f).values
        acc = [((L + al * O)[tr].argmax(1) == y[tr]).mean() for al in grid]
        al = float(grid[int(np.argmax(acc))]); alphas.append(al)
        z = (L + al * O)[te]; z = np.exp(z - z.max(1, keepdims=True)); p1[te] = z / z.sum(1, keepdims=True)
    # stacked version
    p2 = np.zeros((len(d), 4))
    for f in folds:
        tr, te = (d.fold != f).values, (d.fold == f).values
        m = LogisticRegression(max_iter=5000).fit(X[tr], y[tr])
        p2[te] = m.predict_proba(X[te])

    base = d[P].values
    res = {"model": a.model, "alphas": alphas, "agent": metrics(y, base), "one_parameter": metrics(y, p1),
           "stacked": metrics(y, p2)}
    # patient bootstrap: CIs and paired differences
    pats = d.patient_hash.values; up = np.unique(pats); idx = {p: np.where(pats == p)[0] for p in up}
    rng = np.random.default_rng(0)
    B = [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(a.boot)]
    for name, prob in [("one_parameter", p1), ("stacked", p2)]:
        ok, okb = prob.argmax(1) == y, base.argmax(1) == y
        accs = [ok[b].mean() for b in B]; diffs = [ok[b].mean() - okb[b].mean() for b in B]
        aucs = [roc_auc_score(y[b], prob[b], multi_class="ovr") for b in B[:300]]
        res[name]["accuracy_ci"] = [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]
        res[name]["auc_ci"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
        res[name]["diff_vs_agent"] = [float(ok.mean() - okb.mean()), float(np.percentile(diffs, 2.5)),
                                      float(np.percentile(diffs, 97.5))]
        res[name]["fold_accuracy"] = [float(ok[(d.fold == f).values].mean()) for f in folds]
        conf = prob.max(1)
        res[name]["referral_0.7"] = dict(coverage=float((conf >= 0.7).mean()), accuracy=float(ok[conf >= 0.7].mean()))
    # patient-level referral (OPMD or cancer anywhere in the mouth), for comparison with patient-level studies
    d["s"] = d.p_OPMD + d.p_OCA; d["pos"] = d.true.isin(["OPMD", "OCA"])
    g = d.groupby("patient_hash").agg(pos=("pos", "max"), smax=("s", "max"), oca=("true", lambda s: (s == "OCA").any()))
    fpr, tpr, th = roc_curve(g.pos, g.smax); i = int(np.where(tpr >= 0.9)[0][0])
    res["patient_referral"] = dict(patients=int(len(g)), positives=int(g.pos.sum()), auroc=float(roc_auc_score(g.pos, g.smax)),
                                   specificity_at_sens90=float(1 - fpr[i]),
                                   cancer_patients_missed_at_sens90=int((g.oca & (g.smax < th[i])).sum()),
                                   cancer_patients=int(g.oca.sum()),
                                   note="threshold read off the same out-of-fold predictions (optimistic)")
    os.makedirs("results/paper/v13", exist_ok=True)
    json.dump(res, open("results/paper/v13/patient_context.json", "w"), indent=1)
    out = d[["patient_hash", "image_hash", "fold", "true"]].copy()
    out["pred"] = [C[k] for k in p2.argmax(1)]; out["confidence"] = p2.max(1)
    for k, c in enumerate(C):
        out[f"p_{c}"] = p2[:, k]
    os.makedirs(f"results/oral_cancer/{a.model}_ctx/stacked", exist_ok=True)
    out.to_csv(f"results/oral_cancer/{a.model}_ctx/stacked/oof_predictions.csv", index=False)
    for k in ["agent", "one_parameter", "stacked"]:
        r = res[k]
        print(f"{k:14s} acc {r['accuracy']:.3f} {r.get('accuracy_ci', '')} prec {r['precision']:.3f} rec {r['recall']:.3f} "
              f"auc {r['auc']:.3f} oca_rec {r['oca_recall']:.3f} diff {r.get('diff_vs_agent', '')}")
    print("alphas", alphas, "| referral@0.7", res["stacked"]["referral_0.7"], "| patient referral", res["patient_referral"])


if __name__ == "__main__":
    main()
