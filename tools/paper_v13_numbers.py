"""Every number in paper v13, from the pooled out-of-fold predictions under results/oral_cancer.
    python tools/paper_v13_numbers.py  ->  results/paper/v13/numbers.json"""
import glob, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix

C = ["Healthy", "Benign", "OPMD", "OCA"]
M = {"C1": "dinov2_b_lora_meta_448", "C3": "biomedclip_lora_meta_224", "C5": "vit_b_lora_meta_384",
     "C6": "dinov2_b_full_meta_448", "C7": "vit_b_full_meta_384", "D1": "dinov2_b_lora_meta_448_cs",
     "D2": "dinov2_b_lora_meta_448_cs_gce", "D3": "dinov2_b_lora_meta_448_cs_lesion",
     "C1s7": "dinov2_b_lora_meta_448_s7", "C1s123": "dinov2_b_lora_meta_448_s123",
     "META_LR": "metadata_logreg", "META_GBM": "metadata_gbm"}
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = "results/paper/v13"; os.makedirs(OUT, exist_ok=True)
B = 2000
rng = np.random.default_rng(0)


def load(name):
    fs = glob.glob(f"{ROOT}/oral_cancer/{name}/*/oof_predictions.csv")
    if not fs:
        return None
    return pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("image_hash").set_index("image_hash").sort_index()


def core(d, idx=None):
    if idx is not None:
        d = d.iloc[idx]
    P = d[[f"p_{c}" for c in C]].values; y = d.true.map(C.index).values; pr = P.argmax(1)
    return dict(accuracy=(pr == y).mean(), precision=precision_score(y, pr, average="macro", zero_division=0),
                recall=recall_score(y, pr, average="macro", zero_division=0),
                auc=roc_auc_score(y, P, multi_class="ovr", average="macro"))


D = {k: load(v) for k, v in M.items()}
D = {k: v for k, v in D.items() if v is not None}
ref = D["C1"]
pats = ref.patient_hash.values; up = np.unique(pats); pidx = {p: np.where(pats == p)[0] for p in up}
boots = [np.concatenate([pidx[p] for p in rng.choice(up, len(up))]) for _ in range(B)]
res = {"n_images": int(len(ref)), "n_patients": int(len(up)), "models": {}, "paired_vs_C1": {}}
for k, d in D.items():
    full = len(d) == len(ref)
    m = core(d)
    if full:
        bs = [core(d, b) for b in boots[:1000]]
        m["ci"] = {a: [float(np.percentile([x[a] for x in bs], 2.5)), float(np.percentile([x[a] for x in bs], 97.5))] for a in m}
    m["n"] = int(len(d)); m["folds"] = sorted(int(f) for f in d.fold.unique()) if "fold" in d else None
    m["fold_accuracy"] = [float((g.true == g.pred).mean()) for _, g in d.groupby("fold")] if "fold" in d else None
    res["models"][k] = {a: (float(b) if isinstance(b, (float, np.floating)) else b) for a, b in m.items()}
    print(k, {a: round(b, 3) for a, b in m.items() if isinstance(b, float)})
    if full and k != "C1":
        out = {}
        for a in ["accuracy", "precision", "recall", "auc"]:
            diffs = []
            for b in boots[:1000]:
                diffs.append(core(d, b)[a] - core(ref, b)[a])
            out[a] = [float(m[a] - res["models"]["C1"][a]), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        res["paired_vs_C1"][k] = out
        print("   vs C1", {a: [round(x, 3) for x in v] for a, v in out.items()})

# ---- main model detail (C1)
d = ref; P = d[[f"p_{c}" for c in C]].values; y = d.true.map(C.index).values; pr = P.argmax(1)
res["C1_per_class"] = {c: dict(precision=float(precision_score(y == i, pr == i)), recall=float(recall_score(y == i, pr == i)),
                               auc=float(roc_auc_score(y == i, P[:, i])), n=int((y == i).sum())) for i, c in enumerate(C)}
res["C1_confusion"] = confusion_matrix(y, pr).tolist()
les = y > 0; pl = 1 - P[:, 0]
res["C1_screening"] = dict(
    lesion_sens=float((pr[les] > 0).mean()), lesion_spec=float((pr[~les] == 0).mean()), lesion_acc=float(((pr > 0) == les).mean()),
    lesion_auc=float(roc_auc_score(les, pl)),
    susp_auc=float(roc_auc_score(y >= 2, P[:, 2] + P[:, 3])),
    susp_acc=float(((P[:, 2] + P[:, 3] >= 0.5) == (y >= 2)).mean()),
    susp_sens=float((P[y >= 2, 2] + P[y >= 2, 3] >= 0.5).mean()), susp_spec=float((P[y < 2, 2] + P[y < 2, 3] < 0.5).mean()),
    oca_auc=float(roc_auc_score(y == 3, P[:, 3])),
    top2_error=float(1 - (np.argsort(-P, 1)[:, :2] == y[:, None]).any(1).mean()))
# referral (selective prediction)
conf = P.max(1); ok = pr == y
res["C1_referral"] = [dict(gamma=g, coverage=float((conf >= g).mean()), acc_decided=float(ok[conf >= g].mean()),
                           acc_referred=float(ok[conf < g].mean()) if (conf < g).any() else None)
                      for g in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]]
o = np.argsort(-conf); cum = np.cumsum(ok[o]) / np.arange(1, len(ok) + 1)
res["C1_coverage_at_acc"] = {str(a): float(np.where(cum >= a)[0].max() / len(ok)) for a in [0.80, 0.85, 0.90]}
# OCA at 90% specificity
from sklearn.metrics import roc_curve
for k in ["C1", "C6"]:
    dd = D[k]; PP = dd[[f"p_{c}" for c in C]].values; yy = dd.true.map(C.index).values
    fpr, tpr, _ = roc_curve(yy == 3, PP[:, 3]); res.setdefault("oca_sens_at_spec90", {})[k] = float(tpr[fpr <= 0.10].max())
    res.setdefault("oca_recall", {})[k] = float(((PP.argmax(1) == 3) & (yy == 3)).sum() / (yy == 3).sum())
    res.setdefault("oca_auc", {})[k] = float(roc_auc_score(yy == 3, PP[:, 3]))
# ---- error diagnosis
nl = d.groupby("patient_hash").true.nunique(); mixed = d.patient_hash.map(nl) > 1
combo = d.patient_hash.map(d.groupby("patient_hash").true.agg(lambda s: "+".join(sorted(set(s)))))
h = d[d.true == "Healthy"]
pred_mat = pd.DataFrame({k: D[k].pred for k in ["C1", "C3", "C5", "C6", "C7"]})
W = pred_mat.ne(ref.true, axis=0)
cons = (pred_mat.nunique(axis=1) == 1) & W.all(axis=1)
err = d[d.true != d.pred]; pairs = err.groupby(["true", "pred"]).size()
und = lambda a, b: int(pairs.get((a, b), 0) + pairs.get((b, a), 0))
res["diagnosis"] = dict(
    n_errors=int(len(err)), benign_opmd=und("Benign", "OPMD") / len(err), healthy_opmd=und("Healthy", "OPMD") / len(err),
    healthy_benign=und("Healthy", "Benign") / len(err), oca_as_healthy=int(pairs.get(("OCA", "Healthy"), 0)),
    healthy_as_oca=int(pairs.get(("Healthy", "OCA"), 0)),
    mixed_patients=int((nl > 1).sum()), mixed_images=int(mixed.sum()),
    acc_single=float((d.true == d.pred)[~mixed].mean()), acc_mixed=float((d.true == d.pred)[mixed].mean()),
    healthy_to_opmd_allhealthy=float((h.pred == "OPMD")[combo[h.index] == "Healthy"].mean()),
    healthy_to_opmd_with_opmd=float((h.pred == "OPMD")[combo[h.index].str.contains("OPMD")].mean()),
    n_healthy_with_opmd=int(combo[h.index].str.contains("OPMD").sum()),
    all_models_wrong=int(W.all(axis=1).sum()), consensus_wrong=int(cons.sum()),
    consensus_conf07=int((cons & (np.mean([D[k].loc[:, [f"p_{c}" for c in C]].max(axis=1) for k in pred_mat], axis=0) >= 0.7)).sum()),
    consensus_pairs={f"{a}->{b}": int(n) for (a, b), n in (d[cons].true + "->" + d[cons].pred).value_counts().head(6).items()} if False else
    {k: int(v) for k, v in (d[cons].true + "->" + d[cons].pred).value_counts().head(6).items()},
    oracle_upper=float((~W).any(axis=1).mean()))
# image-only reference model (old EfficientNet, image only vs + metadata) for the healthy->OPMD check
for nm in ["efficientnet_b4_cbam_380"]:
    x = load(nm)
    if x is not None:
        xc = x.patient_hash.map(x.groupby("patient_hash").true.agg(lambda s: "+".join(sorted(set(s)))))
        hx = x[x.true == "Healthy"]
        res["diagnosis"]["image_only_healthy_to_opmd_with_opmd"] = float((hx.pred == "OPMD")[xc[hx.index].str.contains("OPMD")].mean())
# seeds
acc = [res["models"][k]["accuracy"] for k in ["C1", "C1s7"] if k in res["models"]]
res["seeds"] = {k: res["models"][k] for k in ["C1", "C1s7", "C1s123"] if k in res["models"]}
json.dump(res, open(f"{OUT}/numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in ["C1_screening", "C1_referral", "C1_coverage_at_acc", "oca_sens_at_spec90", "diagnosis"]}, indent=1, default=float))
