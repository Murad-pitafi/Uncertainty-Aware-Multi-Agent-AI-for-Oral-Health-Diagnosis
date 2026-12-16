"""
Lifecycle governance: audit every stage from data to monitoring, and chain the records.

  stage 1  data audit         -> dataset card     (NIST MAP)
  stage 2  training audit     -> model card       (NIST MEASURE)
  stage 3  release gate       -> release record   (NIST MEASURE / MANAGE)
  stage 4  runtime governance -> action receipts  (NIST MANAGE; see core.py, receipts.py)
  stage 5  monitoring         -> monitoring report and, if needed, a re-audit trigger (NIST MEASURE / MANAGE)

Every record is a signed entry in one hash-chained ledger and names the hash of the record it
depends on (model card -> dataset card -> ..., release -> model card), so a single runtime decision
can be traced back to the release, the model, the data and the policy versions behind it.
Each check returns PASS / WARN / FAIL and lists the NIST AI RMF 1.0 subcategories it evidences.
"""
import base64
import glob
import hashlib
import json
import os
import time
import uuid

import numpy as np
import pandas as pd
import yaml
from cryptography.exceptions import InvalidSignature
from sklearn.metrics import f1_score, roc_auc_score

from .core import POLICY_DIR, canonical

CLASSES = ["Healthy", "Benign", "OPMD", "OCA"]
META_COLS = ["age", "male", "smoking", "betel_quid", "alcohol"]
GENESIS = "0" * 64
b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731


def load_policy(name, policy_dir=POLICY_DIR):
    raw = open(os.path.join(policy_dir, name), "rb").read()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()


NIST, NIST_HASH = load_policy("nist_map.yaml")


def check(cid, status, detail, value=None):
    return {"id": cid, "status": status, "detail": detail, "value": value, "nist": NIST.get(cid, [])}


def summary(checks):
    s = {k: sum(c["status"] == k for c in checks) for k in ("PASS", "WARN", "FAIL")}
    s["verdict"] = "FAIL" if s["FAIL"] else ("WARN" if s["WARN"] else "PASS")
    return s


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha_frame(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).values.tobytes()).hexdigest()


# ------------------------------------------------------------------ metrics shared by stages 2, 3, 5
def probs(d):
    return d[[f"p_{c}" for c in CLASSES]].values


def metrics(d):
    P, y = probs(d), d["true"].map(CLASSES.index).values
    pred = P.argmax(1)
    conf, ok = P.max(1), pred == y
    edges = np.linspace(0, 1, 16)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, 14)
    ece = sum((idx == b).mean() * abs(ok[idx == b].mean() - conf[idx == b].mean()) for b in range(15) if (idx == b).any())
    lesion = d["true"] != "Healthy"
    return {"accuracy": float(ok.mean()),
            "macro_auc": float(roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(4)))),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(4)))),
            "oca_auc": float(roc_auc_score(d["true"] == "OCA", d["p_OCA"])),
            "any_lesion_sensitivity": float(((1 - d["p_Healthy"]) >= 0.5)[lesion].mean()),
            "suspicious_sensitivity": float(((d["p_OPMD"] + d["p_OCA"]) >= 0.5)[d["true"].isin(["OPMD", "OCA"])].mean()),
            "ece": float(ece)}


def patient_ci(d, key, n=500, seed=0):
    rng = np.random.default_rng(seed)
    g = d.groupby("patient_hash").indices
    keys = np.array(list(g))
    vals = [metrics(d.iloc[np.concatenate([g[k] for k in rng.choice(keys, len(keys))])])[key] for _ in range(n)]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


# ------------------------------------------------------------------ stage 1: data audit
def data_audit(oof, dataset_policy="dataset.yaml", raw_dir=None, model_inputs=None):
    """oof: pooled out-of-fold table (patient_hash, image_hash, fold, true). raw_dir: the dataset's
    own CSV/zip files when present (Kaggle); without them the file checks report WARN, never PASS."""
    ds, ds_hash = load_policy(dataset_policy)
    c = []
    missing = [k for k in ("name", "source", "licence", "access", "intended_use") if not ds.get(k)]
    c.append(check("D1_provenance", "FAIL" if missing else "PASS",
                   f"missing {missing}" if missing else f"{ds['name']}; {ds['source']}; {ds['licence']}"))
    if raw_dir and os.path.isdir(raw_dir):
        res = {f: (hashlib.md5(open(os.path.join(raw_dir, f), "rb").read()).hexdigest() == m)
               for f, m in ds["files_md5"].items() if os.path.exists(os.path.join(raw_dir, f))}
        bad = [f for f, ok in res.items() if not ok]
        c.append(check("D2_integrity", "FAIL" if bad else ("PASS" if res else "WARN"),
                       f"MD5 mismatch {bad}" if bad else f"{len(res)} files match recorded MD5", res))
    else:
        c.append(check("D2_integrity", "WARN", "raw files not present here; MD5s recorded, verify on the training machine"))
    folds_per_patient = oof.groupby("patient_hash")["fold"].nunique()
    leak = int((folds_per_patient > 1).sum())
    c.append(check("D3_patient_split", "FAIL" if leak else "PASS",
                   f"{leak} patients appear in more than one test fold" if leak else
                   f"{oof.patient_hash.nunique()} patients, each in exactly one test fold", leak))
    dup = int(oof["image_hash"].duplicated().sum())
    c.append(check("D4_unique_images", "FAIL" if dup else "PASS",
                   f"{dup} images predicted more than once" if dup else f"{len(oof)} images, each predicted once", dup))
    share = oof["true"].value_counts(normalize=True).reindex(CLASSES).fillna(0)
    per_fold = oof.groupby("fold")["true"].value_counts(normalize=True).unstack().reindex(columns=CLASSES).fillna(0)
    dev = float((per_fold - share).abs().max().max())
    rare = [k for k in CLASSES if share[k] < 0.05]
    c.append(check("D5_class_balance", "FAIL" if dev > 0.10 else ("WARN" if dev > 0.05 or rare else "PASS"),
                   f"max fold deviation {dev:.3f}; rare classes (<5%): {rare or 'none'}",
                   {"overall": share.round(4).to_dict(), "max_fold_deviation": dev}))
    inputs = list(model_inputs if model_inputs is not None else META_COLS)
    bad_in = [x for x in inputs if x.lower().replace(" ", "_") in {f.lower().replace(" ", "_") for f in ds["forbidden_inputs"]}]
    c.append(check("D6_leakage_inputs", "FAIL" if bad_in else "PASS",
                   f"label-leaking inputs used: {bad_in}" if bad_in else f"model inputs {inputs} exclude {ds['forbidden_inputs']}"))
    cols = list(oof.columns)
    if raw_dir and os.path.isdir(raw_dir):
        for f in ("Imagewise_Data.csv", "Patientwise_Data.csv"):
            p = os.path.join(raw_dir, f)
            if os.path.exists(p):
                cols += [f"{f}:{x}" for x in pd.read_csv(p, nrows=1).columns]
    import re
    pat = re.compile(r"\b(" + "|".join(map(re.escape, ds["pii_column_patterns"])) + r")\b")
    # file/image name columns hold photo ids such as R-01-01, not a person's name
    pii = [x for x in cols if pat.search(x.lower().split(":")[-1])
           and not re.search(r"image|file|photo", x.lower().split(":")[-1])]
    c.append(check("D7_privacy", "WARN" if pii else "PASS",
                   f"possible identifier columns: {pii}" if pii else "no identifier columns; patient and image ids hashed"))
    c.append(check("D8_consent_licence", "PASS" if ds.get("consent") and ds.get("licence") else "FAIL",
                   f"{ds.get('licence')}; consent: {ds.get('consent')}"))
    card = {"kind": "dataset_card", "dataset": ds["name"], "policy_sha256": ds_hash,
            "n_images": int(len(oof)), "n_patients": int(oof.patient_hash.nunique()),
            "class_counts": oof["true"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict(),
            "split_table_sha256": sha_frame(oof[["patient_hash", "image_hash", "fold", "true"]].sort_values("image_hash")),
            "checks": c, "summary": summary(c)}
    return card


# ------------------------------------------------------------------ stage 2: training audit
TRAIN_KEYS = ("batch_size", "lr", "epochs", "weight_decay", "label_smoothing", "img_size", "backbone")


def training_audit(model, run_dirs, oof, dataset_card_hash, checkpoint_glob=None, metadata=None):
    """run_dirs: one result folder per fold (result.json); oof: pooled out-of-fold predictions;
    metadata: optional per-image table (image_hash, age, male) for subgroup checks."""
    runs = [json.load(open(os.path.join(r, "result.json"))) for r in run_dirs]
    c = []
    folds = sorted(int(r["eval_split"].split("fold")[-1]) for r in runs)
    c.append(check("T1_folds_complete", "PASS" if folds == list(range(5)) else "FAIL", f"folds {folds}", folds))
    miss = sorted({k for r in runs for k in ("torch", "gpu", "python") if not r.get("machine", {}).get(k)})
    nogit = sum(r.get("git_commit") is None and r.get("code_sha256") is None for r in runs)
    c.append(check("T2_provenance", "FAIL" if miss else ("WARN" if nogit else "PASS"),
                   (f"missing machine fields {miss}" if miss else "machine, library and GPU recorded per fold") +
                   (f"; neither git commit nor code hash recorded in {nogit}/{len(runs)} folds" if nogit else "")))
    recorded = {k for r in runs for k in TRAIN_KEYS
                if k in (r.get("extra", {}).get("train_args") or {}) or k in r.get("extra", {})
                or (k == "batch_size" and (r.get("extra", {}).get("train_args") or {}).get(k) is not None)}
    batch = {(r.get("extra", {}).get("train_args") or {}).get("batch_size") for r in runs} - {None}
    absent = [k for k in TRAIN_KEYS if k not in recorded]
    arch = {(r.get("extra", {}).get("backbone"), r.get("extra", {}).get("img_size"),
             tuple(r.get("extra", {}).get("meta_cols") or ())) for r in runs}
    c.append(check("T3_config_consistent", "FAIL" if len(arch) > 1 else ("WARN" if absent else "PASS"),
                   f"{len(arch)} architecture configuration(s) across folds" +
                   (f"; training hyper-parameters not recorded with the run: {absent}" if absent else "") +
                   (f"; batch size differs across folds {sorted(batch)}" if len(batch) > 1 else ""),
                   {"absent": absent, "batch_sizes": sorted(batch)}))
    seeds = {r.get("args", {}).get("seed") for r in runs}
    c.append(check("T4_seed", "PASS" if None not in seeds else "WARN", f"seeds {sorted(s for s in seeds if s is not None)}"))
    m = metrics(oof)
    ci = {k: patient_ci(oof, k) for k in ("macro_auc", "accuracy")}
    c.append(check("T5_performance", "PASS", f"accuracy {m['accuracy']:.3f}, macro AUC {m['macro_auc']:.3f} "
                   f"[{ci['macro_auc'][0]:.3f}, {ci['macro_auc'][1]:.3f}], OCA AUC {m['oca_auc']:.3f}", {**m, "ci": ci}))
    c.append(check("T6_calibration", "PASS" if m["ece"] <= 0.05 else "WARN", f"pooled ECE {m['ece']:.3f}", m["ece"]))
    if metadata is not None:
        d = oof.merge(metadata, on="image_hash")
        sub = {}
        for name, mask in (("female", d.male == 0), ("male", d.male == 1),
                           ("age<45", d.age * 100 < 45), ("age>=45", d.age * 100 >= 45)):
            if mask.sum() >= 50:
                sub[name] = round(float((probs(d[mask]).argmax(1) == d[mask].true.map(CLASSES.index)).mean()), 3)
        gap = max(sub.values()) - min(sub.values()) if sub else 0
        c.append(check("T7_subgroups", "WARN" if gap > 0.10 else "PASS", f"accuracy by subgroup {sub}; max gap {gap:.3f}", sub))
    else:
        c.append(check("T7_subgroups", "WARN", "not computed here: needs per-image age and sex (run on the training machine)"))
    recorded_w = [r.get("extra", {}).get("weights_sha256") for r in runs]
    ck = sorted(glob.glob(checkpoint_glob)) if checkpoint_glob else []
    hashes = {f"fold{k}": h for k, h in enumerate(recorded_w) if h} or {os.path.relpath(p): sha_file(p) for p in ck}
    c.append(check("T8_weights_hash", "PASS" if len(hashes) == len(runs) else "WARN",
                   f"{len(hashes)} weight hashes recorded" if hashes else
                   "weights hash not recorded with the run and weights not present here", hashes))
    pred_hash = sha_frame(oof.sort_values("image_hash"))
    c.append(check("T9_predictions_hash", "PASS", f"out-of-fold predictions sha256 {pred_hash[:16]}...", pred_hash))
    fold_f1 = [f1_score(g.true, [CLASSES[i] for i in probs(g).argmax(1)], average="macro", labels=CLASSES)
               for _, g in oof.groupby("fold")]
    sd = float(np.std(fold_f1, ddof=1))
    c.append(check("T10_fold_stability", "PASS" if sd <= 0.07 else "WARN", f"fold macro-F1 SD {sd:.3f}", sd))
    return {"kind": "model_card", "model": model, "dataset_card_sha256": dataset_card_hash,
            "architecture": [list(a) for a in arch][0] if len(arch) == 1 else None,
            "metrics": {**m, "fold_sd_macro_f1": sd}, "predictions_sha256": pred_hash,
            "checks": c, "summary": summary(c)}


# ------------------------------------------------------------------ stage 3: release gate
def release_gate(model_card, model_card_hash, data_card, criteria="release_criteria.yaml"):
    crit, crit_hash = load_policy(criteria)
    results = {}
    for k, rule in crit["criteria"].items():
        v = model_card["metrics"][k]
        ok = (v >= rule["min"]) if "min" in rule else (v <= rule["max"])
        results[k] = {"value": round(v, 4), "rule": {x: rule[x] for x in ("min", "max") if x in rule}, "pass": bool(ok)}
    audits_ok = data_card["summary"]["FAIL"] == 0 and model_card["summary"]["FAIL"] == 0
    approved = all(r["pass"] for r in results.values()) and audits_ok
    failed = [k for k, r in results.items() if not r["pass"]] + ([] if audits_ok else ["audit FAIL"])
    locked = bool(crit.get("locked"))
    decision = ("APPROVED" if approved else "REJECTED") + ("" if locked else " (PROVISIONAL: criteria not locked)")
    return {"kind": "release_record", "release_id": str(uuid.uuid4()), "model": model_card["model"],
            "model_card_sha256": model_card_hash, "criteria_sha256": crit_hash, "criteria": results,
            "criteria_locked": locked, "locked_by": crit.get("locked_by"), "locked_on": crit.get("locked_on"),
            "decision": decision, "failed": failed,
            "requires_sign_off_by": crit["sign_off_role"], "nist": NIST["R_release_gate"]}


# ------------------------------------------------------------------ stage 5: monitoring
def mmd_test(X, Y, n_perm=100, rng=None):
    rng = rng or np.random.default_rng(0)
    Z = np.vstack([X, Y])
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    sigma2 = np.median(D[D > 0]) or 1.0
    K = np.exp(-D / (2 * sigma2))
    n = len(X)

    def stat(idx):
        a, b = idx[:n], idx[n:]
        Kxx, Kyy, Kxy = K[np.ix_(a, a)], K[np.ix_(b, b)], K[np.ix_(a, b)]
        m, k = len(a), len(b)
        return ((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (k * (k - 1))
                - 2 * Kxy.mean())

    idx = np.arange(len(Z))
    s0 = stat(idx)
    null = [stat(rng.permutation(idx)) for _ in range(n_perm)]
    return float(s0), float((1 + sum(v >= s0 for v in null)) / (1 + n_perm))


def drop_test(successes, n, base, margin):
    """One-sided binomial test that the window's rate is below the release baseline minus a margin."""
    from scipy.stats import binomtest
    if n == 0:
        return 1.0
    return float(binomtest(int(successes), int(n), max(base - margin, 1e-6), alternative="less").pvalue)


def monitor(stream, reference, baseline, window=100, margin=0.05, alpha=0.01, patience=2, n_perm=100, seed=0):
    """stream: cases in arrival order with model probabilities and the clinician's / biopsy diagnosis.
    A window ALERTs when accuracy or suspicious-lesion sensitivity is significantly below the release
    baseline minus a margin (one-sided binomial test, p < alpha), or when the probability profile drifts
    from the release distribution (MMD permutation test, p < alpha); `patience` consecutive alerting
    windows TRIGGER re-audit and retraining."""
    rng = np.random.default_rng(seed)
    ref = probs(reference)[rng.choice(len(reference), min(300, len(reference)), replace=False)]
    rows, run, trigger = [], 0, None
    for w in range(len(stream) // window):
        d = stream.iloc[w * window:(w + 1) * window]
        hits = probs(d).argmax(1) == d.true.map(CLASSES.index).values
        acc = float(hits.mean())
        susp = d.true.isin(["OPMD", "OCA"]).values
        found = ((d.p_OPMD + d.p_OCA) >= 0.5).values[susp]
        sens = float(found.mean()) if susp.any() else float("nan")
        p_acc = drop_test(hits.sum(), len(hits), baseline["accuracy"], margin)
        p_sens = drop_test(found.sum(), len(found), baseline["suspicious_sensitivity"], margin)
        _, p = mmd_test(probs(d), ref, n_perm, rng)
        reasons = (["accuracy"] if p_acc < alpha else []) + (["sensitivity"] if p_sens < alpha else []) + \
                  (["drift"] if p < alpha else [])
        run = run + 1 if reasons else 0
        if run >= patience and trigger is None:
            trigger = w
        rows.append({"window": w, "accuracy": acc, "suspicious_sensitivity": sens, "mmd_p": p,
                     "alert": reasons, "triggered": trigger is not None and w >= trigger})
    return {"kind": "monitoring_report", "windows": rows, "trigger_window": trigger,
            "nist": NIST["M_monitoring"] + NIST["M_trigger"]}


# ------------------------------------------------------------------ the lifecycle ledger
class LifecycleLedger:
    """One signed, hash-chained ledger for all stages. Each entry: payload (a card, record or report),
    the payload's own sha256, the hashes it depends on, a signer and a nonce."""

    def __init__(self, keys: dict):
        self.keys = keys  # signer name -> Ed25519PrivateKey
        self.entries = []

    @property
    def head(self):
        return self.entries[-1]["hash"] if self.entries else GENESIS

    def append(self, payload, signer, refs=()):
        body = {"seq": len(self.entries), "time": time.time(), "nonce": b64(os.urandom(16)), "prev": self.head,
                "signer": signer, "refs": list(refs), "payload_sha256": hashlib.sha256(canonical(payload)).hexdigest(),
                "payload": payload}
        msg = canonical(body)
        sig = self.keys[signer].sign(msg)
        e = {"body": body, "sig": b64(sig), "hash": hashlib.sha256(msg + sig).hexdigest()}
        self.entries.append(e)
        return e

    def checkpoint(self, signer):
        msg = canonical({"seq": len(self.entries) - 1, "hash": self.head})
        return {"seq": len(self.entries) - 1, "hash": self.head, "signer": signer, "sig": b64(self.keys[signer].sign(msg))}


def verify_ledger(entries, pubs, checkpoint=None):
    prev, nonces, known = GENESIS, set(), set()
    for i, e in enumerate(entries):
        b = e["body"]
        try:
            msg = canonical(b)
            sig = base64.b64decode(e["sig"])
            pubs[b["signer"]].verify(sig, msg)
        except (InvalidSignature, KeyError, ValueError, TypeError):
            return False, i, "bad signature"
        if hashlib.sha256(msg + sig).hexdigest() != e["hash"]:
            return False, i, "hash mismatch"
        if hashlib.sha256(canonical(b["payload"])).hexdigest() != b["payload_sha256"]:
            return False, i, "payload altered"
        if b["seq"] != i or b["prev"] != prev:
            return False, i, "broken chain"
        if b["nonce"] in nonces:
            return False, i, "replayed nonce"
        if any(r not in known for r in b["refs"]):
            return False, i, "reference to an unknown record"
        nonces.add(b["nonce"])
        known.add(b["payload_sha256"])
        prev = e["hash"]
    if checkpoint is not None:
        try:
            pubs[checkpoint["signer"]].verify(base64.b64decode(checkpoint["sig"]),
                                              canonical({"seq": checkpoint["seq"], "hash": checkpoint["hash"]}))
        except (InvalidSignature, KeyError):
            return False, len(entries), "bad checkpoint"
        if checkpoint["seq"] != len(entries) - 1 or checkpoint["hash"] != prev:
            return False, len(entries), "ledger does not reach checkpoint"
    return True, None, "ok"


def trace(entries, payload_sha256):
    """Follow refs back from one record to the start: returns [(kind, sha256), ...]."""
    by = {e["body"]["payload_sha256"]: e["body"] for e in entries}
    out, todo, seen = [], [payload_sha256], set()
    while todo:
        h = todo.pop()
        if h in seen:
            continue
        seen.add(h)
        b = by.get(h)
        if b is None:
            out.append(("MISSING", h))
            continue
        out.append((b["payload"].get("kind"), h))
        todo += b["refs"]
    return out
