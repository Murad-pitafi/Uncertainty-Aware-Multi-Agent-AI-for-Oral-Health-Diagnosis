"""
Inference-only evaluation of a small pretrained vision-language model (no fine-tuning) as the
explanation agent, run fully on the Kaggle GPU (images never leave the session).

Two conditions on the same images:
  zero_shot  the VLM alone: photo + five risk factors -> category, short diagnosis, explanation
  grounded   our framework: photo + the oral cancer agent's calibrated OUT-OF-FOLD output
             (class, probabilities, confidence, decision) -> category, diagnosis, explanation,
             then passed through the governance layer (rule C5: faithful explanation)

Reference text = the dataset's "Clinical Diagnosis" column (free text written by the clinicians).
It is never a model input here; it is only used to score the generated diagnosis.

Metrics
  text      ROUGE-1/2/L (F1), BLEU (sacreBLEU corpus + smoothed sentence BLEU), chrF, BERTScore (optional),
            exact / contained match, on the generated "diagnosis" vs the clinical diagnosis
  category  accuracy and macro-F1 vs the true class (and, grounded, agreement with the agent)
  governance share of explanations PERMITTED / DENIED by the governance layer (llm.explain, rule C5)
  runtime   seconds per image, generated tokens per second, peak GPU memory, invalid-JSON rate
  CIs       patient-level bootstrap (2,000) for ROUGE-L, sentence BLEU and accuracy

Usage (the Kaggle notebook calls these):
  python tools/vlm_eval.py generate --shard 0 --nshards 2 --gpu 0 &
  python tools/vlm_eval.py generate --shard 1 --nshards 2 --gpu 1 &
  python tools/vlm_eval.py score
  python tools/vlm_eval.py selftest            # no GPU: checks parsing, joining and scoring on fake outputs
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_summary import CLASSES, ensemble_oof, find_runs, load_oof  # noqa: E402

OUT = "results/vlm"
# first that loads and passes the sanity check. MedGemma (Google, medical Gemma 3) is gated: accept its licence on
# Hugging Face and set HF_TOKEN. If it cannot load, the run falls back to Qwen and model.json records which one ran.
MODELS = ["google/medgemma-4b-it", "Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2-VL-2B-Instruct"]


def is_gemma(name):
    return "gemma" in name.lower()
SYSTEM = ("You are an oral medicine assistant helping a clinician in a low-resource clinic. "
          "You look at intraoral photographs. Answer only with the JSON object requested, no other text.")
FORMAT = ('Reply with JSON only: {"category": one of "Healthy", "Benign", "OPMD", "OCA", '
          '"diagnosis": the most likely specific clinical diagnosis in 2-6 words, '
          '"explanation": 2-3 short sentences for the clinician on the visible features and the next step}.')
CATS = "Healthy = normal mucosa; Benign = benign lesion; OPMD = oral potentially malignant disorder; OCA = oral cancer."


# ------------------------------------------------------------------ data
def image_key(path):
    return os.path.splitext(os.path.basename(str(path)))[0].lower()


def hkey(path):
    return hashlib.sha1(image_key(path).encode()).hexdigest()[:12]


def find_cache(input_root, size=512):
    cands = sorted(glob.glob(f"data/oral_cancer_cache/{size}_crop/prepared.csv")) + \
        sorted(glob.glob(f"{input_root}/**/{size}_crop/prepared.csv", recursive=True))
    for c in cands:
        t = pd.read_csv(c, dtype={"patient_id": str})
        root = os.path.dirname(c)
        t["cached_path"] = [os.path.join(root, r) for r in t["cached_rel"]]
        if t["cached_path"].map(os.path.exists).mean() > 0.99:
            return t
    # cache attached as a zip inside the dataset (Kaggle does not always extract nested zips)
    import zipfile
    for z in sorted(glob.glob(f"{input_root}/**/*oral_cancer_cache*.zip", recursive=True)):
        tgt = "data/_cache_unzip"
        if not glob.glob(f"{tgt}/**/{size}_crop/prepared.csv", recursive=True):
            print("extracting", z)
            zipfile.ZipFile(z).extractall(tgt)
        for c in glob.glob(f"{tgt}/**/{size}_crop/prepared.csv", recursive=True):
            t = pd.read_csv(c, dtype={"patient_id": str})
            root = os.path.dirname(c)
            t["cached_path"] = [os.path.join(root, r) for r in t["cached_rel"]]
            if t["cached_path"].map(os.path.exists).mean() > 0.99:
                return t
    raise SystemExit("No prepared image cache found: attach the private oral-cancer-cache dataset.")


def find_raw(input_root):
    """Directory holding Imagewise_Data.csv and Patientwise_Data.csv: attached, local, or fetched from Zenodo."""
    for d in ["data/oral_cancer_raw"] + sorted({os.path.dirname(p) for p in glob.glob(
            f"{input_root}/**/Imagewise_Data.csv", recursive=True)}):
        if os.path.exists(os.path.join(d, "Imagewise_Data.csv")) and os.path.exists(os.path.join(d, "Patientwise_Data.csv")):
            return d
    token = os.environ.get("ZENODO_ACCESS_TOKEN") or os.environ.get("ZENODO_TOKEN")
    if token:
        from overnight import RAW, fetch
        os.makedirs(RAW, exist_ok=True)
        if all(fetch(n, token) for n in ("Imagewise_Data.csv", "Patientwise_Data.csv")):
            return RAW
    raise SystemExit("Imagewise_Data.csv / Patientwise_Data.csv not found and no Zenodo token to fetch them.")


def diagnosis_column(iw):
    for c in iw.columns:
        if re.sub(r"[^a-z]", "", c.lower()) in ("clinicaldiagnosis", "diagnosis"):
            return c
    raise SystemExit(f"No clinical diagnosis column in Imagewise_Data.csv: {list(iw.columns)}")


def image_column(iw, keys):
    best, score = None, 0.0
    for c in iw.columns:
        s = iw[c].dropna().astype(str).head(400).map(image_key).isin(keys).mean()
        if s > score:
            best, score = c, s
    if score < 0.5:
        raise SystemExit("Cannot match Imagewise_Data.csv rows to the cached images.")
    return best


CLASSIFIER = "dinov2_b_lora_meta_448"   # C1, the paper's diagnostic model


def ensemble_predictions(results_root, classifier=None):
    """Out-of-fold predictions of the diagnostic model the VLM is grounded on.
    classifier: a model name under results/oral_cancer (default C1), or 'e3' for the old CNN ensemble."""
    classifier = classifier or CLASSIFIER
    runs = find_runs(results_root)
    oofs = {m: load_oof(r) for m, r in runs.items()}
    if classifier == "e3":
        members = [m for m in sorted(oofs) if re.search(r"_cbam_meta_\d+$", m)]
        return ensemble_oof([oofs[m] for m in members]).set_index("image_hash")
    if classifier not in oofs:
        raise SystemExit(f"No out-of-fold predictions for {classifier} under {results_root}; have {sorted(oofs)}")
    d = oofs[classifier].copy()
    if "confidence" not in d:
        d["confidence"] = d[[f"p_{k}" for k in CLASSES]].max(axis=1)
    print(f"Grounding classifier: {classifier}")
    return d.set_index("image_hash")


def build_table(args):
    from oral_cancer_agent.data import attach_metadata, refresh_patient_ids
    t = find_cache(args.input_root)
    raw = find_raw(args.input_root)
    t = refresh_patient_ids(t, raw, verbose=False)
    t = attach_metadata(t, raw, verbose=False)
    iw = pd.read_csv(os.path.join(raw, "Imagewise_Data.csv"))
    keys = set(t["rel_path"].map(image_key))
    icol, dcol = image_column(iw, keys), diagnosis_column(iw)
    ref = dict(zip(iw[icol].astype(str).map(image_key), iw[dcol].astype(str).str.strip()))
    t["key"] = t["rel_path"].map(image_key)
    t["image_hash"] = t["rel_path"].map(hkey)
    t["reference"] = t["key"].map(ref)
    ens = ensemble_predictions(args.results, args.classifier)
    t = t[t["image_hash"].isin(ens.index) & t["reference"].notna()].copy()
    for c in ["patient_hash", "true", "pred", "confidence"] + [f"p_{k}" for k in CLASSES]:
        t[c] = ens.loc[t["image_hash"], c].values
    assert (t["true"] == t["label"]).mean() > 0.99, "labels of cache and OOF predictions disagree"
    t = t.sort_values("image_hash").reset_index(drop=True)
    if args.n and args.n < len(t):  # stratified subset: every OCA image, the rest proportionally
        oca = t[t["true"] == "OCA"]
        rest = t[t["true"] != "OCA"]
        k = args.n - len(oca)
        take = [g.sample(max(1, round(k * len(g) / len(rest))), random_state=0) for _, g in rest.groupby("true")]
        t = pd.concat([oca] + take).sort_values("image_hash").reset_index(drop=True)
    print(f"{len(t)} images, {t['patient_hash'].nunique()} patients; reference column {dcol!r}")
    print("Most common clinical diagnoses:", t["reference"].value_counts().head(12).to_dict())
    return t


# ------------------------------------------------------------------ prompts
def risk_text(r):
    age = int(round(r["age"] * 100))
    sex = {1.0: "male", 0.0: "female"}.get(float(r["male"]), "sex not recorded")
    yn = lambda v: "yes" if v >= 0.5 else "no / not reported"  # noqa: E731
    return (f"Patient: age {age}, {sex}; smoking: {yn(r['smoking'])}; betel quid / areca: "
            f"{yn(r['betel_quid'])}; alcohol: {yn(r['alcohol'])}.")


def decision(r, gamma=0.7):
    susp = r["p_OPMD"] + r["p_OCA"]
    refer = r["pred"] in ("OPMD", "OCA") or susp >= 0.5 or r["confidence"] < gamma
    return ("REFER" if refer else "ROUTINE"), ("certain" if r["confidence"] >= gamma else "uncertain")


def prompt(r, condition):
    if condition == "zero_shot":
        return f"{risk_text(r)}\nCategories: {CATS}\nClassify this oral photograph. {FORMAT}"
    probs = ", ".join(f"{k} {r[f'p_{k}']:.2f}" for k in CLASSES)
    dec, cert = decision(r)
    return (f"{risk_text(r)}\nCategories: {CATS}\n"
            f"A validated diagnostic agent has already assessed this photograph: category {r['pred']} "
            f"(calibrated probabilities: {probs}; confidence {r['confidence']:.2f}, {cert}); decision {dec}.\n"
            f"Do not change the category or the probabilities: copy the agent's category. Name the most likely "
            f"specific clinical diagnosis consistent with that category and with what is visible, and explain it. "
            f"{FORMAT}")


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    out = {"category": None, "diagnosis": "", "explanation": "", "valid_json": False}
    if m:
        try:
            j = json.loads(m.group(0))
            out.update({k: str(j.get(k, "")).strip() for k in ("category", "diagnosis", "explanation")})
            out["valid_json"] = True
        except json.JSONDecodeError:
            pass
    if not out["valid_json"]:  # salvage "category": "X" style fragments
        for k in ("category", "diagnosis", "explanation"):
            mm = re.search(rf'"{k}"\s*:\s*"([^"]*)"', text)
            if mm:
                out[k] = mm.group(1).strip()
    cat = (out["category"] or "").strip().lower()
    out["category"] = next((c for c in CLASSES if c.lower() == cat), None) or \
        next((c for c in CLASSES if c.lower() in cat), None)
    return out


# ------------------------------------------------------------------ generation
def load_vlm(name, dtype):
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as Auto
    except ImportError:
        from transformers import AutoModelForVision2Seq as Auto
    if is_gemma(name):   # fixed 896 px SigLIP input, 256 image tokens
        proc = AutoProcessor.from_pretrained(name)
    else:
        proc = AutoProcessor.from_pretrained(name, min_pixels=256 * 28 * 28, max_pixels=448 * 448)
    proc.tokenizer.padding_side = "left"
    model = Auto.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa").to("cuda").eval()
    return proc, model


def generate_batch(proc, model, imgs, prompts, max_new):
    import torch  # noqa: F401  (inference_mode below)
    msgs = [[{"role": "system", "content": SYSTEM},
             {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}] for p in prompts]
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    gemma = "gemma" in type(model).__name__.lower()
    inp = proc(text=texts, images=[[im] for im in imgs] if gemma else imgs, padding=True,
               return_tensors="pt").to("cuda", dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
    new = out[:, inp["input_ids"].shape[1]:]
    toks = int((new != proc.tokenizer.pad_token_id).sum())
    return proc.batch_decode(new, skip_special_tokens=True), toks


def batch_size(name, requested):
    """MedGemma's 896 px SigLIP encoder (4,096 patches) has no fused attention kernel on a T4: each image
    materialises 16 x 4096 x 4096 fp32 attention scores (1 GiB) per layer. Batch 4 hit out-of-memory on a
    16 GB T4, so Gemma runs one image at a time."""
    return 1 if is_gemma(name) else requested


def sane(texts):
    ok = [parse(t)["category"] is not None for t in texts]
    return sum(ok) >= max(1, len(ok) // 2)


def cmd_generate(args):
    import torch
    from PIL import Image
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    t = build_table(args)
    t = t.iloc[args.shard::args.nshards]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"generations_shard{args.shard}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(j["image_hash"], j["condition"]) for j in map(json.loads, open(path))}
    probe = t.head(4)
    chosen = None
    for name in ([args.model] if args.model else MODELS):
        # Gemma 3 overflows in fp16; bf16 runs on a T4 (slower, emulated). Qwen is fine in fp16.
        for dtype in ((torch.bfloat16, torch.float16) if is_gemma(name) else (torch.float16, torch.float32)):
            try:
                proc, model = load_vlm(name, dtype)
                bs = batch_size(name, args.batch)
                outs = []
                for j in range(0, len(probe), bs):
                    pb = probe.iloc[j:j + bs]
                    o, _ = generate_batch(proc, model, [Image.open(p).convert("RGB") for p in pb.cached_path],
                                          [prompt(r, "zero_shot") for _, r in pb.iterrows()], 96)
                    outs += o
                if sane(outs):
                    chosen = (name, str(dtype).replace("torch.", ""))
                    break
                print(f"{name} {dtype}: outputs not usable, e.g. {outs[0][:120]!r}")
            except Exception as e:
                print(f"{name} {dtype}: {type(e).__name__}: {e}")
            model = None
            torch.cuda.empty_cache()
        if chosen:
            break
    if not chosen:
        raise SystemExit("No VLM could be loaded and produce valid output.")
    print("Using", chosen)
    args.batch = batch_size(chosen[0], args.batch)
    print("batch size", args.batch)
    json.dump({"model": chosen[0], "dtype": chosen[1]}, open(os.path.join(args.out, "model.json"), "w"))
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    with open(path, "a") as f:
        for cond in args.conditions.split(","):
            todo = t[[(h, cond) not in done for h in t.image_hash]]
            for i in range(0, len(todo), args.batch):
                if (time.time() - t0) / 3600 > args.budget_hours:
                    print("time budget reached; stopping (score uses what is done)")
                    return
                b = todo.iloc[i:i + args.batch]
                imgs = [Image.open(p).convert("RGB") for p in b.cached_path]
                s = time.time()
                outs, toks = generate_batch(proc, model, imgs, [prompt(r, cond) for _, r in b.iterrows()], args.max_new)
                dt = time.time() - s
                for (_, r), o in zip(b.iterrows(), outs):
                    f.write(json.dumps({"image_hash": r.image_hash, "condition": cond, "raw": o,
                                        "sec_per_image": dt / len(b), "tok_per_sec": toks / dt,
                                        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}) + "\n")
                f.flush()
                if (i // args.batch) % 20 == 0:
                    print(f"[shard {args.shard}] {cond} {i + len(b)}/{len(todo)}  {dt / len(b):.2f}s/img", flush=True)


# ------------------------------------------------------------------ scoring
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


# The recorded clinical diagnoses are clinicians' shorthand: abbreviations (OSF, OLP, VBD, ...) and
# misspellings. Lexical metrics would then penalise a correct "oral submucous fibrosis" against "OSF".
# The normalised reference expands standard abbreviations and corrects spelling; nothing else changes.
ABBREV = {"osf": "oral submucous fibrosis", "olp": "oral lichen planus", "olr": "oral lichenoid reaction",
          "lr": "lichenoid reaction", "vbd": "vesiculobullous disease", "ofg": "orofacial granulomatosis",
          "rau": "recurrent aphthous ulceration", "pvl": "proliferative verrucous leukoplakia",
          "dle": "discoid lupus erythematosus", "fep": "fibroepithelial polyp", "mrg": "median rhomboid glossitis",
          "ca": "carcinoma"}
SPELL = {"leukplakia": "leukoplakia", "leukopakia": "leukoplakia", "leukolpka": "leukoplakia",
         "leukoplia": "leukoplakia", "erythroplkia": "erythroplakia", "erythma": "erythema",
         "multiform": "multiforme", "candiasis": "candidiasis", "trumatic": "traumatic", "apthous": "aphthous",
         "geogrphic": "geographic", "toungue": "tongue", "lichan": "lichen", "mucolele": "mucocele",
         "mucosele": "mucocele", "mucosil": "mucocele", "kertitis": "keratosis", "alevolar": "alveolar",
         "payogenic": "pyogenic", "papiloma": "papilloma", "zpster": "zoster", "verrucus": "verrucous",
         "verucouss": "verrucous", "veruco": "verruco", "verrucopappilary": "verrucopapillary",
         "caoted": "coated", "bitting": "biting", "chelitis": "cheilitis", "folialte": "foliate",
         "papilitis": "papillitis", "epithelail": "epithelial", "petichiae": "petechiae", "phebolith": "phlebolith",
         "opeculum": "operculum", "paroid": "parotid", "orifce": "orifice", "cycst": "cyst",
         "leukodema": "leukoedema", "depaillation": "depapillation", "mucos": "mucosa", "homogenous": "homogeneous"}


def normalise_reference(s):
    words = re.findall(r"[A-Za-z]+|[^A-Za-z\s]", str(s))
    out = [ABBREV.get(w.lower(), SPELL.get(w.lower(), w.lower())) if w.isalpha() else w for w in words]
    return re.sub(r"\s+([+/)])", r" \1", " ".join(out)).replace("( ", "(").strip()


def patient_boot(df, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = df.groupby("patient_hash").indices
    keys = np.array(list(g))
    v = [fn(df.iloc[np.concatenate([g[k] for k in rng.choice(keys, len(keys))])]) for _ in range(n)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def text_scores(hyp, ref, bertscore=True):
    import sacrebleu
    from rouge_score import rouge_scorer
    hyp = [str(h).lower() for h in hyp]  # all metrics case-insensitive (ROUGE lowercases anyway)
    ref = [str(r).lower() for r in ref]
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rs = [sc.score(r, h) for h, r in zip(hyp, ref)]
    per = pd.DataFrame({k: [x[k].fmeasure for x in rs] for k in ("rouge1", "rouge2", "rougeL")})
    per["bleu_sent"] = [sacrebleu.sentence_bleu(h, [r], smooth_method="exp").score / 100 for h, r in zip(hyp, ref)]
    per["exact"] = [float(norm(h) == norm(r)) for h, r in zip(hyp, ref)]
    per["contains"] = [float(bool(norm(r)) and (norm(r) in norm(h) or norm(h) in norm(r)) and bool(norm(h)))
                       for h, r in zip(hyp, ref)]
    # clinical diagnoses are short (often 1-4 words), so 4-gram BLEU is mostly zero; report BLEU-1/2 as well
    from sacrebleu.metrics import BLEU
    corpus = {f"bleu{n}_corpus": BLEU(max_ngram_order=n).corpus_score(hyp, [ref]).score / 100 for n in (1, 2, 4)}
    corpus["chrf"] = sacrebleu.corpus_chrf(hyp, [ref]).score / 100
    if bertscore:
        try:
            from bert_score import score as bs
            _, _, F = bs(hyp, ref, lang="en", rescale_with_baseline=True, verbose=False)
            per["bertscore_f1"] = F.numpy()
        except Exception as e:
            print("BERTScore skipped:", type(e).__name__, e)
    return per, corpus


def cmd_score(args):  # noqa: C901
    from sklearn.metrics import f1_score
    from governance import Action, GovernanceEngine
    t = build_table(args).set_index("image_hash")
    rows = [json.loads(line) for p in sorted(glob.glob(os.path.join(args.out, "generations_shard*.jsonl")))
            for line in open(p)]
    if not rows:
        raise SystemExit("No generations found.")
    g = pd.DataFrame(rows).drop_duplicates(["image_hash", "condition"], keep="last")
    g = g.join(g["raw"].map(parse).apply(pd.Series))
    g = g.join(t[["patient_hash", "true", "pred", "confidence", "reference"] + [f"p_{k}" for k in CLASSES]],
               on="image_hash")
    engine = GovernanceEngine()
    res = {"model": json.load(open(os.path.join(args.out, "model.json"))) if os.path.exists(
        os.path.join(args.out, "model.json")) else None, "conditions": {}}
    per_all = []
    for cond, d in g.groupby("condition"):
        d = d.reset_index(drop=True)
        hyp = d["diagnosis"].fillna("").tolist()
        per, corpus = text_scores(hyp, d["reference"].tolist(), bertscore=not args.no_bertscore)
        d = pd.concat([d, per], axis=1)
        cat = d["category"].fillna("none")
        acc = lambda x: float((x["category"] == x["true"]).mean())  # noqa: E731
        verdicts = []
        for _, r in d.iterrows():
            probs = {k: float(r[f"p_{k}"]) for k in CLASSES}
            a = Action("explainer", "llm.explain", "visit", {"stated_class": r["category"], "stated_probs": probs},
                       {"pred_class": r["pred"], "probs": probs, "confidence": float(r["confidence"])})
            verdicts.append(engine.decide(a).verdict.name)
        d["governance"] = verdicts
        out = {"n": len(d), "patients": int(d["patient_hash"].nunique()),
               "valid_json": float(d["valid_json"].mean()),
               "text": {k: float(per[k].mean()) for k in per.columns} | corpus,
               "text_ci": {k: patient_boot(d, lambda x, k=k: x[k].mean()) for k in ("rougeL", "bleu_sent")},
               "category_accuracy": acc(d), "category_accuracy_ci": patient_boot(d, acc),
               "category_macro_f1": float(f1_score(d["true"], cat, labels=CLASSES, average="macro", zero_division=0)),
               "category_recall": {c: float((d.loc[d.true == c, "category"] == c).mean()) for c in CLASSES},
               "agreement_with_agent": float((d["category"] == d["pred"]).mean()),
               "agent_accuracy_same_images": float((d["pred"] == d["true"]).mean()),
               "governance": {v: float((d["governance"] == v).mean()) for v in ("PERMIT", "REVIEW", "DENY")},
               "runtime": {"sec_per_image": float(d["sec_per_image"].mean()),
                           "tok_per_sec": float(d["tok_per_sec"].mean()),
                           "peak_mem_gb": float(d["peak_mem_gb"].max())}}
        res["conditions"][cond] = out
        per_all.append(d.assign(condition=cond))
        print(f"\n== {cond}  (n={out['n']})")
        print(json.dumps({k: out[k] for k in ("valid_json", "text", "category_accuracy", "category_macro_f1",
                                               "agreement_with_agent", "governance", "runtime")}, indent=1))
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "vlm_eval.json"), "w"), indent=2)
    # shareable per-image file: hashes, generated text and scores only (no file names, no images)
    keep = ["image_hash", "patient_hash", "condition", "true", "pred", "category", "diagnosis", "explanation",
            "reference", "valid_json", "rouge1", "rouge2", "rougeL", "bleu_sent", "governance"]
    pd.concat(per_all)[[c for c in keep if c in per_all[0].columns]].to_csv(
        os.path.join(args.out, "vlm_per_image.csv"), index=False)
    write_table(res, args.out)


def cmd_rescore(args):
    """Re-score saved generations (vlm_per_image.csv) against raw and normalised references; no GPU or images."""
    from sklearn.metrics import f1_score
    d0 = pd.read_csv(args.per_image or os.path.join(args.out, "vlm_per_image.csv"))
    res = {}
    for cond, d in d0.groupby("condition"):
        d = d.reset_index(drop=True)
        hyp = d["diagnosis"].fillna("").astype(str).tolist()
        r = {"n": len(d), "category_accuracy": float((d["category"] == d["true"]).mean()),
             "category_macro_f1": float(f1_score(d["true"], d["category"].fillna("none"), labels=CLASSES,
                                                 average="macro", zero_division=0))}
        for name, ref in (("raw", d["reference"].astype(str)), ("normalised", d["reference"].map(normalise_reference))):
            per, corpus = text_scores(hyp, ref.tolist(), bertscore=not args.no_bertscore)
            dd = pd.concat([d.drop(columns=[c for c in per.columns if c in d.columns]), per], axis=1)
            r[name] = {k: float(per[k].mean()) for k in per.columns} | corpus
            r[name + "_ci"] = {k: patient_boot(dd, lambda x, k=k: x[k].mean(), n=args.boot)
                               for k in ("rouge1", "rougeL", "bleu_sent")}
        res[cond] = r
        print(cond, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["normalised"].items()}))
    json.dump(res, open(os.path.join(os.path.dirname(args.per_image) if args.per_image else args.out, "vlm_rescored.json"), "w"), indent=2)


def write_table(res, out):
    rows = []
    for cond, r in res["conditions"].items():
        t = r["text"]
        rows.append(f"| {cond} | {r['n']} | {t['rouge1']:.3f} | {t['rouge2']:.3f} | {t['rougeL']:.3f} "
                    f"[{r['text_ci']['rougeL'][0]:.3f}, {r['text_ci']['rougeL'][1]:.3f}] | {t['bleu1_corpus']:.3f} | "
                    f"{t['bleu2_corpus']:.3f} | {t['bleu4_corpus']:.3f} | "
                    f"{t['bleu_sent']:.3f} | {t['chrf']:.3f} | {t.get('bertscore_f1', float('nan')):.3f} | "
                    f"{r['category_accuracy']:.3f} | {r['category_macro_f1']:.3f} | {r['agreement_with_agent']:.3f} | "
                    f"{r['governance']['PERMIT']:.3f} | {r['runtime']['sec_per_image']:.2f} |")
    head = ("| Condition | n | ROUGE-1 | ROUGE-2 | ROUGE-L [95% CI] | BLEU-1 | BLEU-2 | BLEU-4 | BLEU (sent.) | chrF | "
            "BERTScore | Category acc. | Macro-F1 | Agrees w/ agent | Gov. permit | s/img |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    open(os.path.join(out, "vlm_eval.md"), "w").write(head + "\n" + "\n".join(rows) + "\n")
    print("\n" + head + "\n" + "\n".join(rows))


# ------------------------------------------------------------------ self-test (no GPU, no images)
def cmd_selftest(args):
    ens = ensemble_predictions(args.results, args.classifier).reset_index()
    rng = np.random.default_rng(0)
    vocab = {"Healthy": ["Normal mucosa"], "Benign": ["Traumatic ulcer", "Fibroma"],
             "OPMD": ["Leukoplakia", "Oral submucous fibrosis", "Oral lichen planus"],
             "OCA": ["Squamous cell carcinoma"]}
    d = ens.sample(300, random_state=0).reset_index(drop=True)
    d["reference"] = [rng.choice(vocab[c]) for c in d["true"]]
    for k in ("age", "male", "smoking", "betel_quid", "alcohol"):
        d[k] = rng.random(len(d))
    raws = []
    for i, r in d.iterrows():
        cond = "grounded" if i % 2 else "zero_shot"
        cat = r["pred"] if cond == "grounded" else rng.choice(CLASSES)
        dx = rng.choice(vocab[cat])
        raws.append({"image_hash": r.image_hash, "condition": cond, "sec_per_image": 1.0, "tok_per_sec": 20.0,
                     "peak_mem_gb": 7.0, "raw": ("Sure. " if i % 7 == 0 else "") +
                     json.dumps({"category": cat, "diagnosis": dx, "explanation": "x"})})
        assert parse(raws[-1]["raw"])["category"] == cat
    assert prompt(d.iloc[0], "grounded") and prompt(d.iloc[0], "zero_shot")
    g = pd.DataFrame(raws)
    g = g.join(g["raw"].map(parse).apply(pd.Series)).merge(d, on="image_hash")
    for cond, x in g.groupby("condition"):
        per, corpus = text_scores(x["diagnosis"].tolist(), x["reference"].tolist(), bertscore=False)
        print(cond, {k: round(float(per[k].mean()), 3) for k in per}, {k: round(v, 3) for k, v in corpus.items()},
              "acc", round(float((x.category == x.true).mean()), 3))
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "score", "rescore", "selftest"])
    ap.add_argument("--per-image", default=None, help="default: <--out>/vlm_per_image.csv")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--model", default=None, help=f"default: first usable of {MODELS}")
    ap.add_argument("--conditions", default="grounded,zero_shot")
    ap.add_argument("--classifier", default=CLASSIFIER,
                    help="diagnostic model whose prediction the VLM is given (default C1); 'e3' = old CNN ensemble")
    ap.add_argument("--n", type=int, default=0, help="0 = all 3,000 images; else stratified subset (all OCA kept)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--budget-hours", type=float, default=5.0)
    ap.add_argument("--no-bertscore", action="store_true")
    args = ap.parse_args()
    {"generate": cmd_generate, "score": cmd_score, "rescore": cmd_rescore, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
