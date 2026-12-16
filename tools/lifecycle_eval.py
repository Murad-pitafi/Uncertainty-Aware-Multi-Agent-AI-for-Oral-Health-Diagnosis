"""
End-to-end lifecycle governance on the real study results (no GPU, no images).

  1. data audit of the oral cancer split           -> dataset card
  2. training audit of every model                 -> model cards
  3. release gate (policies/release_criteria.yaml) -> release records (signed by the clinical lead)
  4. runtime governance of the released model      -> action receipts, anchored in the lifecycle ledger
  5. monitoring: clean stream, degraded pipelines and a population shift, replayed from the
     released model's out-of-fold predictions (degradation = predictions of a weaker real model)
  +  lineage trace from runtime to data, tampering tests on the lifecycle ledger

Writes results/paper/lifecycle_eval.json and lifecycle_eval.md.
Usage: python tools/lifecycle_eval.py --root results --out results/paper
"""
import argparse
import copy
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_summary import find_runs, load_oof  # noqa: E402
from governance import Action, GovernanceEngine, ReceiptLedger, new_key  # noqa: E402
from governance.core import canonical  # noqa: E402
from governance.lifecycle import (CLASSES, LifecycleLedger, data_audit, metrics, monitor,  # noqa: E402
                                  release_gate, trace, training_audit, verify_ledger)

PRETTY = {"efficientnet_b4_cbam_380": "E0 EfficientNet-B4 + CBAM, image only",
          "efficientnet_b4_cbam_meta_380": "E1 + risk factors", "efficientnet_b4_cbam_meta_448": "E2 E1 at 448 px",
          "convnext_tiny_cbam_meta_384": "E3 ConvNeXt-T + CBAM + risk factors",
          "metadata_logreg": "Risk factors only (LR)", "metadata_gbm": "Risk factors only (GBM)",
          "dinov2_b_lora_meta_448": "C1 DINOv2-B + LoRA", "dinov2_l_lora_meta_448": "C2 DINOv2-L + LoRA",
          "biomedclip_lora_meta_224": "C3 BiomedCLIP + LoRA", "medsiglip_lora_meta_448": "C4 MedSigLIP + LoRA",
          "vit_b_lora_meta_384": "C5 ViT-B/16 + LoRA",
          "dinov2_b_full_meta_448": "C6 DINOv2-B full FT", "vit_b_full_meta_384": "C7 ViT-B/16 full FT",
          "dinov2_b_lora_meta_448_cs": "D1 colour-safe", "dinov2_b_lora_meta_448_cs_gce": "D2 colour-safe + GCE",
          "dinov2_b_lora_meta_448_cs_lesion": "D3 colour-safe + lesion aux",
          "dinov2_b_lora_meta_448_s7": "C1 seed 7",
          "convnextv2_b_full_meta_384": "C8 ConvNeXt-V2-B full FT", "dinov3_b_lora_meta_448": "C9 DINOv3-B + LoRA", "dinov2_b_lora_meta_448_s123": "C1 seed 123"}
WEAK = "metadata_logreg"   # real predictions of a model that never sees the photo: a "broken camera" stand-in


def per_image_metadata(raw_dir, cache_dir):
    """image_hash, age, male for the subgroup check (T7); None where the dataset is not present."""
    import hashlib
    try:
        from oral_cancer_agent.data import attach_metadata, load_prepared, refresh_patient_ids
        t = load_prepared(cache_dir, 512)
        if t is None or not os.path.exists(os.path.join(raw_dir, "Patientwise_Data.csv")):
            return None
        t = attach_metadata(refresh_patient_ids(t, raw_dir, verbose=False), raw_dir, verbose=False)
        key = t["rel_path"].map(lambda p: hashlib.sha1(os.path.splitext(os.path.basename(str(p)))[0].lower()
                                                       .encode()).hexdigest()[:12])
        return t.assign(image_hash=key)[["image_hash", "age", "male"]]
    except Exception as e:
        print("subgroup metadata unavailable:", type(e).__name__, e)
        return None


def stream_scenarios(oof, weak, runs=20, seed=0, onset=10, window=100):
    """Yield (scenario, run, stream). Streams are 3,000 cases in random order; from window `onset` on:
    degraded-k: a share k of cases gets the weak model's probabilities for the same image;
    shift: only OPMD/OCA cases arrive (a screening camp), predictions unchanged."""
    rng = np.random.default_rng(seed)
    w = weak.set_index("image_hash").loc[oof.image_hash, [f"p_{c}" for c in CLASSES]].values
    for r in range(runs):
        order = rng.permutation(len(oof))
        base = oof.iloc[order].reset_index(drop=True)
        wk = w[order]
        yield "clean", r, base
        for share in (0.5, 1.0):
            s = base.copy()
            hit = np.arange(len(s)) >= onset * window
            hit &= rng.random(len(s)) < share
            s.loc[hit, [f"p_{c}" for c in CLASSES]] = wk[hit]
            yield f"degraded-{int(share * 100)}%", r, s
        susp = base[base.true.isin(["OPMD", "OCA"])]
        tail = susp.sample(len(base) - onset * window, replace=True, random_state=int(rng.integers(1e9)))
        yield "shift (OPMD/OCA only)", r, __import__("pandas").concat([base.iloc[:onset * window], tail],
                                                                        ignore_index=True)


def tamper(entries, kind, rng):
    es = copy.deepcopy(entries)
    i = rng.randrange(1, len(es) - 1)
    p = es[i]["body"]["payload"]
    if kind == "edit dataset card":
        j = next(k for k, e in enumerate(es) if e["body"]["payload"]["kind"] == "dataset_card")
        es[j]["body"]["payload"]["n_images"] += 1
    elif kind == "edit model metric":
        j = next(k for k, e in enumerate(es) if e["body"]["payload"]["kind"] == "model_card")
        es[j]["body"]["payload"]["metrics"]["accuracy"] += 0.05
    elif kind == "flip release decision":
        j = next(k for k, e in enumerate(es) if e["body"]["payload"]["kind"] == "release_record")
        es[j]["body"]["payload"]["decision"] = "APPROVED" if es[j]["body"]["payload"]["decision"] != "APPROVED" else "REJECTED"
    elif kind == "re-hash edited payload":
        p["tampered"] = True
        es[i]["body"]["payload_sha256"] = __import__("hashlib").sha256(canonical(p)).hexdigest()
    elif kind == "corrupt signature":
        s = bytearray(__import__("base64").b64decode(es[i]["sig"]))
        s[rng.randrange(len(s))] ^= 1 << rng.randrange(8)
        es[i]["sig"] = __import__("base64").b64encode(bytes(s)).decode()
    elif kind == "delete record":
        del es[i]
    elif kind == "reorder records":
        es[i], es[i + 1] = es[i + 1], es[i]
    elif kind == "replay record":
        es.insert(i + 1, copy.deepcopy(es[i]))
    elif kind == "dangling reference":
        es[i]["body"]["refs"] = ["f" * 64]
    elif kind == "truncate tail":
        del es[i:]
    elif kind == "forge with rogue key":
        rogue = new_key()
        es[i]["body"]["payload"]["forged"] = True
        b = es[i]["body"]
        b["payload_sha256"] = __import__("hashlib").sha256(canonical(b["payload"])).hexdigest()
        es[i]["sig"] = __import__("base64").b64encode(rogue.sign(canonical(b))).decode()
    return es


TAMPERS = ["edit dataset card", "edit model metric", "flip release decision", "re-hash edited payload",
           "corrupt signature", "delete record", "reorder records", "replay record", "dangling reference",
           "truncate tail", "forge with rogue key"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--raw-dir", default="data/oral_cancer_raw")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--models", default="", help="comma list; default: the E0-E3 study models + baselines")
    ap.add_argument("--cache-dir", default="data/oral_cancer_cache")
    ap.add_argument("--stages", default="audit,release,runtime,monitor,tamper",
                    help="on Kaggle use audit,release (monitoring and tampering need no GPU)")
    args = ap.parse_args()
    found = find_runs(args.root)
    oofs = {m: load_oof(r).reset_index(drop=True) for m, r in found.items()}
    keys = {k: new_key() for k in ("data_steward", "ml_engineer", "clinical_lead", "governance_service", "monitor")}
    pubs = {k: v.public_key() for k, v in keys.items()}
    led = LifecycleLedger(keys)
    res = {}

    models = [m for m in args.models.split(",") if m] or [k for k in PRETTY if k in oofs]
    models = [m for m in models if m in oofs]
    meta = per_image_metadata(args.raw_dir, args.cache_dir)
    # 1. data audit (the split is identical for every model; audit it once on the first model's table)
    first = models[0]
    dcard = data_audit(oofs[first], raw_dir=args.raw_dir)
    d_entry = led.append(dcard, "data_steward")
    res["data_audit"] = dcard
    print("DATA", dcard["summary"], [(c["id"], c["status"]) for c in dcard["checks"]])

    # 2. training audit + 3. release gate, every model
    res["models"] = {}
    released = None
    for m in models:
        dirs = [found[m][k][1] for k in sorted(found[m])]
        mc = training_audit(m, dirs, oofs[m], d_entry["body"]["payload_sha256"], metadata=meta)
        mce = led.append(mc, "ml_engineer", refs=[d_entry["body"]["payload_sha256"]])
        rr = release_gate(mc, mce["body"]["payload_sha256"], dcard)
        rre = led.append(rr, "clinical_lead", refs=[mce["body"]["payload_sha256"]])
        res["models"][m] = {"name": PRETTY.get(m, m), "audit": mc["summary"],
                            "checks": {c["id"]: c["status"] for c in mc["checks"]},
                            "warnings": [c["detail"] for c in mc["checks"] if c["status"] != "PASS"],
                            "details": {c["id"]: c["detail"] for c in mc["checks"]},
                            "release": rr["decision"], "failed": rr["failed"], "criteria": rr["criteria"]}
        print(f"{PRETTY.get(m, m):40s} audit {mc['summary']['verdict']:4s} release {rr['decision']:8s} {rr['failed']}")
        if rr["decision"].startswith("APPROVED") and (released is None or mc["metrics"]["macro_auc"] > released[2]["metrics"]["macro_auc"]):
            released = (m, rre, mc)

    stages = set(args.stages.split(","))
    os.makedirs(args.out, exist_ok=True)
    if released is None or "runtime" not in stages:
        res["released"] = released[0] if released else None
        json.dump(res, open(os.path.join(args.out, "lifecycle_eval.json"), "w"), indent=2, default=str)
        print("released:", res["released"])
        return
    # 4. runtime receipts for the released model, anchored in the lifecycle ledger
    m_rel, rel_entry, rel_card = released
    rel_hash = rel_entry["body"]["payload_sha256"]
    engine = GovernanceEngine()
    refs = {**engine.governance_refs(), "release": {"version": rel_entry["body"]["payload"]["release_id"], "sha256": rel_hash}}
    rl = ReceiptLedger(keys["governance_service"])
    agent = new_key()
    for r in oofs[m_rel].head(500).itertuples(index=False):
        p = {c: float(getattr(r, f"p_{c}")) for c in CLASSES}
        pred = max(p, key=p.get)
        a = Action("dentist", "case.close" if pred in ("Healthy", "Benign") else "case.refer", "visit", {},
                   {"pred_class": pred, "probs": p, "confidence": p[pred], "suspicious": p["OPMD"] + p["OCA"],
                    "drift_p": 1.0, "visit_exists": True})
        rl.append(a, engine.decide(a), refs, agent, "oral-cancer-agent")
    anchor = led.append({"kind": "runtime_anchor", "release_sha256": rel_hash, "n_receipts": len(rl.receipts),
                         "receipts_head": rl.head, "checkpoint": rl.checkpoint()}, "governance_service", refs=[rel_hash])

    # 5. monitoring
    baseline = metrics(oofs[m_rel])
    weak = oofs[WEAK]
    agg = {}
    for scen, r, stream in stream_scenarios(oofs[m_rel], weak, runs=args.runs):
        rep = monitor(stream, oofs[m_rel], baseline, seed=r)
        a = agg.setdefault(scen, {"runs": 0, "triggered": 0, "delays": [], "false_before_onset": 0, "reasons": {}})
        a["runs"] += 1
        t = rep["trigger_window"]
        if t is not None:
            if scen == "clean" or t < 10:
                a["false_before_onset"] += 1
            if scen != "clean" and t >= 10:
                a["triggered"] += 1
                a["delays"].append(t - 10 + 1)
            elif scen == "clean":
                a["triggered"] += 1
        for w in rep["windows"]:
            for why in w["alert"]:
                a["reasons"][why] = a["reasons"].get(why, 0) + 1
        if r == 0:
            mon_entry = led.append({k: v for k, v in rep.items()} | {"scenario": scen}, "monitor",
                                   refs=[rel_hash, anchor["body"]["payload_sha256"]])
    res["monitoring"] = {s: {"runs": a["runs"], "trigger_rate": a["triggered"] / a["runs"],
                             "false_triggers_before_onset": a["false_before_onset"],
                             "median_delay_windows": float(np.median(a["delays"])) if a["delays"] else None,
                             "alert_reasons": a["reasons"]} for s, a in agg.items()}
    for s, v in res["monitoring"].items():
        print(f"MONITOR {s:24s} {v}")

    # lineage + verification + tampering
    cp = led.checkpoint("governance_service")
    ok, _, why = verify_ledger(led.entries, pubs, cp)
    chain = trace(led.entries, mon_entry["body"]["payload_sha256"])
    res["lineage"] = {"ledger_records": len(led.entries), "verified": ok, "reason": why,
                      "trace_from_monitoring": [k for k, _ in chain], "released_model": PRETTY.get(m_rel, m_rel),
                      "receipts_link_release": all(x["payload"]["governance"]["release"]["sha256"] == rel_hash
                                                   for x in rl.receipts)}
    print("LINEAGE", res["lineage"])
    rng = random.Random(1)
    res["tamper"] = {}
    for kind in TAMPERS:
        hit = sum(not verify_ledger(tamper(led.entries, kind, rng), pubs, cp)[0] for _ in range(args.trials))
        res["tamper"][kind] = {"trials": args.trials, "detected": hit}
        print(f"TAMPER {kind:26s} {hit}/{args.trials}")
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "lifecycle_eval.json"), "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
