"""
Conformal prediction sets for the agent: instead of one class, a set of classes that contains the true
class for at least 1-alpha of photographs. Calibration scores come from the out-of-fold predictions of the
four folds not being tested (so every photograph's set is built without its own label).

  LAC       score 1 - p_true                        (smallest sets on average)
  APS       cumulative mass down to the true class  (adapts set size to difficulty)
  Mondrian  LAC with a separate threshold per true class -> coverage holds for every class, incl. cancer

    python tools/conformal.py [--model dinov2_b_lora_meta_448] -> results/paper/v13/conformal.json
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

C = ["Healthy", "Benign", "OPMD", "OCA"]; P = [f"p_{c}" for c in C]


def qhat(scores, alpha):
    n = len(scores); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.sort(scores)[min(k, n) - 1]


def aps_scores(prob, y):
    o = np.argsort(-prob, 1); s = np.take_along_axis(prob, o, 1); cum = np.cumsum(s, 1)
    pos = np.argmax(o == y[:, None], 1)
    return cum[np.arange(len(y)), pos]


def aps_sets(prob, q):
    o = np.argsort(-prob, 1); s = np.take_along_axis(prob, o, 1); cum = np.cumsum(s, 1)
    k = (cum < q).sum(1) + 1
    sets = np.zeros_like(prob, bool)
    for i in range(len(prob)):
        sets[i, o[i, :k[i]]] = True
    return sets


def summarise(sets, y):
    cov = sets[np.arange(len(y)), y]; size = sets.sum(1); single = size == 1
    return dict(coverage=float(cov.mean()), mean_size=float(size.mean()),
                singleton_share=float(single.mean()), singleton_accuracy=float(cov[single].mean()) if single.any() else None,
                coverage_by_class={c: float(cov[y == i].mean()) for i, c in enumerate(C)},
                size_hist={int(k): float((size == k).mean()) for k in range(1, 5)},
                cancer_in_set_for_true_cancer=float(sets[y == 3, 3].mean()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="dinov2_b_lora_meta_448")
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in glob.glob(f"results/oral_cancer/{a.model}/*/oof_predictions.csv")]).drop_duplicates("image_hash").reset_index(drop=True)
    prob = d[P].values; y = d.true.map(C.index).values; folds = d.fold.values
    res = {"model": a.model}
    for alpha in (0.10, 0.05):
        sets = {k: np.zeros_like(prob, bool) for k in ("LAC", "APS", "Mondrian")}
        for f in np.unique(folds):
            cal, te = folds != f, folds == f
            q = qhat(1 - prob[cal, y[cal]], alpha); sets["LAC"][te] = (1 - prob[te]) <= q
            qa = qhat(aps_scores(prob[cal], y[cal]), alpha); sets["APS"][te] = aps_sets(prob[te], qa)
            for k in range(4):
                m = cal & (y == k); qk = qhat(1 - prob[m, k], alpha); sets["Mondrian"][te, k] = (1 - prob[te, k]) <= qk
            empty = ~sets["Mondrian"][te].any(1)            # never return an empty set: fall back to the top class
            if empty.any():
                ti = np.where(te)[0][empty]; sets["Mondrian"][ti, prob[ti].argmax(1)] = True
        res[f"alpha_{alpha}"] = {k: summarise(v, y) for k, v in sets.items()}
        for k, v in res[f"alpha_{alpha}"].items():
            print(f"alpha {alpha} {k:9s} cov {v['coverage']:.3f} size {v['mean_size']:.2f} single {v['singleton_share']:.2f} "
                  f"(acc {v['singleton_accuracy']:.3f}) cancer-in-set {v['cancer_in_set_for_true_cancer']:.3f} "
                  f"by class {[round(x,3) for x in v['coverage_by_class'].values()]} sizes {v['size_hist']}")
    os.makedirs("results/paper/v13", exist_ok=True)
    json.dump(res, open("results/paper/v13/conformal.json", "w"), indent=1)


if __name__ == "__main__":
    main()
