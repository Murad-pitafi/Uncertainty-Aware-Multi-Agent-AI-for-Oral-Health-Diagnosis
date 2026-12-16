"""Top-1 / top-2 error (four-class) for every model, pooled out-of-fold, with patient-bootstrap 95% CIs.
Also per-class top-2 recall (true class among the two most probable).  Writes results/paper/topk_error.json."""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_summary import CLASSES, ensemble_oof, find_runs, load_oof  # noqa: E402

def topk_hits(d, k):
    P = d[[f"p_{c}" for c in CLASSES]].values
    y = d.true.map(CLASSES.index).values
    top = np.argsort(-P, 1)[:, :k]
    return (top == y[:, None]).any(1)

def boot(d, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = d.groupby("patient_hash").indices
    keys = np.array(list(g))
    v = [fn(d.iloc[np.concatenate([g[k] for k in rng.choice(keys, len(keys))])]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5]).tolist()

runs = find_runs("results")
oofs = {m: load_oof(r) for m, r in runs.items()}
mem = [m for m in sorted(oofs) if re.search(r"_cbam_meta_\d+$", m)]
oofs["ensemble_meta"] = ensemble_oof([oofs[m] for m in mem])
out = {}
for m, d in oofs.items():
    if d is None: continue
    d = d.reset_index(drop=True)
    r = {}
    for k in (1, 2):
        f = lambda x, k=k: 1 - topk_hits(x, k).mean()
        r[f"top{k}_error"] = [float(f(d))] + boot(d, f)
    h2 = topk_hits(d, 2)
    r["top2_recall_by_class"] = {c: float(h2[(d.true == c).values].mean()) for c in CLASSES}
    out[m] = r
    print(f"{m:35s} top1 {r['top1_error'][0]:.3f} [{r['top1_error'][1]:.3f},{r['top1_error'][2]:.3f}]  "
          f"top2 {r['top2_error'][0]:.3f} [{r['top2_error'][1]:.3f},{r['top2_error'][2]:.3f}]  ",
          {c: round(v, 3) for c, v in r["top2_recall_by_class"].items()})
json.dump(out, open("results/paper/topk_error.json", "w"), indent=2)
