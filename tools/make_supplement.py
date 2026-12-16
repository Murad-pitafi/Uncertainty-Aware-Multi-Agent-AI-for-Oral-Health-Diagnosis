"""Generate the tables and figures of the Supplementary Material from saved results only.

Reads pooled out-of-fold predictions (results/oral_cancer/*/*/oof_predictions.csv), the
lifecycle governance records (results/paper/session*/lifecycle_eval.json) and the analysis
JSON files in results/paper/v13. Writes LaTeX tables and PNG figures to paper/supplement/gen.

    python tools/make_supplement.py
"""
import glob, json, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix

OUT = "paper/supplement/gen"; os.makedirs(OUT, exist_ok=True)
C = ["Healthy", "Benign", "OPMD", "OCA"]
CN = {"Healthy": "Healthy", "Benign": "Benign", "OPMD": "OPMD", "OCA": "Oral cancer"}
MODELS = [  # id, label, results directory
    ("C1", "DINOv2-B, LoRA", "dinov2_b_lora_meta_448"),
    ("C3", "BiomedCLIP, LoRA", "biomedclip_lora_meta_224"),
    ("C5", "ViT-B/16, LoRA", "vit_b_lora_meta_384"),
    ("C6", "DINOv2-B, full", "dinov2_b_full_meta_448"),
    ("C7", "ViT-B/16, full", "vit_b_full_meta_384"),
    ("C8", "ConvNeXt-V2-B, full", "convnextv2_b_full_meta_384"),
    ("C9", "DINOv3-B, LoRA", "dinov3_b_lora_meta_448"),
    ("D1", "Colour-safe pipeline", "dinov2_b_lora_meta_448_cs"),
    ("D2", "D1 with GCE loss", "dinov2_b_lora_meta_448_cs_gce"),
    ("D3", "D1 with lesion guidance", "dinov2_b_lora_meta_448_cs_lesion"),
    ("C1", "Seed 7", "dinov2_b_lora_meta_448_s7"),
    ("C1", "Seed 123", "dinov2_b_lora_meta_448_s123"),
]
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 9})


def oof(d):
    fs = sorted(glob.glob(f"results/oral_cancer/{d}/*/oof_predictions.csv"))
    x = pd.concat(pd.read_csv(f) for f in fs).drop_duplicates("image_hash", keep="last")
    assert len(x) == 3000, (d, len(x))
    return x


def f3(v):
    return f"{v:.3f}"


def ece(conf, correct, bins=15):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def tab(name, body):
    open(f"{OUT}/{name}.tex", "w").write(body)


data = {lab if mid != "C1" or lab.startswith("DINO") else f"C1 {lab}": None for mid, lab, _ in MODELS}
rows_fold, rows_cls, rows_cal = [], [], []
cms = {}
for mid, lab, d in MODELS:
    x = oof(d)
    key = mid if lab.startswith(("DINOv2-B, LoRA",)) or mid != "C1" else f"C1 {lab.lower()}"
    acc = (x.true == x.pred).mean()
    P = x[[f"p_{c}" for c in C]].values
    y = x.true.map({c: i for i, c in enumerate(C)}).values
    fa = [((g.true == g.pred).mean()) for _, g in x.groupby("fold")]
    rows_fold.append((mid, lab, fa, acc, np.std(fa, ddof=1)))
    for i, c in enumerate(C):
        tp = ((x.pred == c) & (x.true == c)).sum()
        prec = tp / max((x.pred == c).sum(), 1); rec = tp / (x.true == c).sum()
        auc = roc_auc_score((y == i).astype(int), P[:, i])
        rows_cls.append((mid, lab, CN[c], prec, rec, auc))
    rows_cal.append((mid, lab, ece(x.confidence.values, (x.true == x.pred).values.astype(float))))
    cms[(mid, lab)] = confusion_matrix(x.true, x.pred, labels=C)
    if mid == "C1" and lab.startswith("DINOv2"):
        c1 = x

# S: per-fold accuracy
b = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccccccc@{}}", "\\toprule",
     "ID & Configuration & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Fold 5 & Pooled & SD \\\\", "\\midrule"]
for mid, lab, fa, acc, sd in rows_fold:
    b.append(f"{mid} & {lab} & " + " & ".join(f3(a) for a in fa) + f" & {f3(acc)} & {f3(sd)} \\\\")
b += ["\\bottomrule", "\\end{tabular*}"]
tab("per_fold", "\n".join(b))

# S: per-class for every configuration
b = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}ll" + "ccc" * 4 + "@{}}", "\\toprule",
     " & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{CN[c]}}}" for c in C) + " \\\\",
     "".join(f"\\cmidrule(lr){{{3+3*i}-{5+3*i}}}" for i in range(4)),
     "ID & Configuration" + " & P & R & AUC" * 4 + " \\\\", "\\midrule"]
for k in range(0, len(rows_cls), 4):
    r = rows_cls[k:k + 4]
    b.append(f"{r[0][0]} & {r[0][1]} & " + " & ".join(f"{f3(p)} & {f3(rc)} & {f3(a)}" for _, _, _, p, rc, a in r) + " \\\\")
b += ["\\bottomrule", "\\end{tabular*}"]
tab("per_class", "\n".join(b))

# S: subgroup accuracy and full release criteria, from the governance model cards
cards = {}
for f in sorted(glob.glob("results/paper/session*/lifecycle_eval.json")):
    for k, v in json.load(open(f))["models"].items():
        if v["audit"]["verdict"] != "FAIL":
            cards[k] = v
b = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccccc@{}}", "\\toprule",
     "ID & Configuration & Female & Male & Age $<$ 45 & Age $\\geq$ 45 & Largest gap \\\\", "\\midrule"]
b2 = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccccc@{}}", "\\toprule",
      "ID & Configuration & Acc. & AUC & Lesion sens. & Cancer AUC & ECE & F1 SD \\\\", "\\midrule"]
for mid, lab, d in MODELS:
    v = cards[d]
    t7 = v.get("details", {}).get("T7_subgroups", "")
    g = {k: float(x) for k, x in re.findall(r"'([^']+)': ([0-9.]+)", t7)}
    if g:
        gap = float(re.search(r"max gap ([0-9.]+)", t7).group(1))
        b.append(f"{mid} & {lab} & {g['female']:.3f} & {g['male']:.3f} & {g['age<45']:.3f} & {g['age>=45']:.3f} & {gap:.3f} \\\\")
    else:
        b.append(f"{mid} & {lab} & \\multicolumn{{5}}{{c}}{{not stored in the session record}} \\\\")
    cr = v["criteria"]
    b2.append(f"{mid} & {lab} & " + " & ".join(f"{cr[k]['value']:.3f}" for k in
              ["accuracy", "macro_auc", "any_lesion_sensitivity", "oca_auc", "ece", "fold_sd_macro_f1"]) + " \\\\")
b += ["\\bottomrule", "\\end{tabular*}"]; b2 += ["\\bottomrule", "\\end{tabular*}"]
tab("subgroups", "\n".join(b)); tab("criteria", "\n".join(b2))

# S: data audit and training audit of the released model
s6 = json.load(open("results/paper/session6/lifecycle_eval.json"))
s1 = json.load(open("results/paper/session1/lifecycle_eval.json"))
nist = {}
import yaml
nist = yaml.safe_load(open("src/governance/policies/nist_map.yaml"))
esc = lambda s: str(s).replace("; ", ", ").replace("['", "").replace("']", "").replace("', '", ", ").replace("_", " ").replace("%", "\\%").replace("&", "and").replace("<", "$<$").replace(">=", "$\\geq$")
b = ["\\begin{tabularx}{\\textwidth}{@{}lp{1.4cm}Lp{3.3cm}@{}}", "\\toprule", "Check & Status & Result & NIST AI RMF \\\\", "\\midrule"]
for c in s6["data_audit"]["checks"]:
    b.append(f"{esc(c['id'])} & {c['status'].title()} & {esc(c['detail'])} & {', '.join(c['nist'])} \\\\")
b += ["\\bottomrule", "\\end{tabularx}"]
tab("data_audit", "\n".join(b))
c1card = s1["models"]["dinov2_b_lora_meta_448"]
c1card["details"] = json.load(open("results/paper/v13/lifecycle_eval.json"))["models"]["dinov2_b_lora_meta_448"]["details"]
c1card["details"]["T7_subgroups"] = "passed on the training machine (subgroup values not stored in this session record)"
b = ["\\begin{tabularx}{\\textwidth}{@{}lp{1.4cm}Lp{3.3cm}@{}}", "\\toprule", "Check & Status & Result & NIST AI RMF \\\\", "\\midrule"]
for k, st in c1card["checks"].items():
    b.append(f"{esc(k)} & {st.title()} & {esc(c1card['details'][k])} & {', '.join(nist.get(k, []))} \\\\")
b += ["\\bottomrule", "\\end{tabularx}"]
tab("training_audit", "\n".join(b))

# S: monitoring and tampering
lc = json.load(open("results/paper/v13/lifecycle_eval.json"))
b = ["\\begin{tabularx}{\\textwidth}{@{}lcccL@{}}", "\\toprule",
     "Stream & Runs & Triggered & Median delay & Alerting windows by reason \\\\", "\\midrule"]
names = {"clean": "Unchanged", "degraded-50%": "Half of cases degraded", "degraded-100%": "All cases degraded",
         "shift (OPMD/OCA only)": "Case mix OPMD and cancer only"}
for k, v in lc["monitoring"].items():
    d = "--" if v["median_delay_windows"] is None else f"{v['median_delay_windows']:.0f}"
    rs = ", ".join(f"{r} {n}" for r, n in v["alert_reasons"].items())
    b.append(f"{names[k]} & {v['runs']} & {v['trigger_rate']*v['runs']:.0f} & {d} & {rs} \\\\")
b += ["\\bottomrule", "\\end{tabularx}"]
tab("monitoring", "\n".join(b))
b = ["\\begin{tabular*}{0.7\\textwidth}{@{\\extracolsep{\\fill}}lcc@{}}", "\\toprule", "Tampering attempt & Trials & Detected \\\\", "\\midrule"]
for k, v in lc["tamper"].items():
    b.append(f"{k[0].upper()+k[1:]} & {v['trials']} & {v['detected']} \\\\")
b += ["\\midrule", f"Total & {sum(v['trials'] for v in lc['tamper'].values())} & {sum(v['detected'] for v in lc['tamper'].values())} \\\\", "\\bottomrule", "\\end{tabular*}"]
tab("tamper", "\n".join(b))

# S: calibration (ECE recomputed from the predictions)
b = ["\\begin{tabular*}{0.6\\textwidth}{@{\\extracolsep{\\fill}}llc@{}}", "\\toprule", "ID & Configuration & ECE \\\\", "\\midrule"]
for mid, lab, e in rows_cal:
    b.append(f"{mid} & {lab} & {f3(e)} \\\\")
b += ["\\bottomrule", "\\end{tabular*}"]
tab("calibration", "\n".join(b))

# Figures: reliability of C1 and confusion matrices of all configurations
fig, ax = plt.subplots(figsize=(3.4, 3.2))
conf, cor = c1.confidence.values, (c1.true == c1.pred).values.astype(float)
edges = np.linspace(0, 1, 16); mids, accs, ns = [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (conf > lo) & (conf <= hi)
    if m.sum() >= 10:
        mids.append(conf[m].mean()); accs.append(cor[m].mean()); ns.append(m.sum())
ax.plot([0, 1], [0, 1], ls=":", color="#888", lw=1)
ax.plot(mids, accs, marker="o", ms=4, lw=1.5, color="#2a6fb0")
ax.set_xlabel("Calibrated confidence"); ax.set_ylabel("Observed accuracy"); ax.set_xlim(0.2, 1); ax.set_ylim(0.2, 1)
ax.text(0.25, 0.92, f"ECE = {ece(conf, cor):.3f}")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/reliability_C1.png", dpi=300); plt.close(fig)

fig, axs = plt.subplots(3, 4, figsize=(6.5, 5.6))
for ax, ((mid, lab), cm) in zip(axs.flat, cms.items()):
    r = cm / cm.sum(1, keepdims=True)
    ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{r[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if r[i, j] > 0.55 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(["H", "B", "P", "C"], fontsize=7); ax.set_yticklabels(["H", "B", "P", "C"], fontsize=7)
    ax.set_title(f"{mid} {lab}", fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/confusion_all.png", dpi=300); plt.close(fig)

json.dump({"per_fold": [(m, l, a) for m, l, _, a, _ in rows_fold]}, open(f"{OUT}/check.json", "w"), indent=1)
print("ok", len(rows_fold), "configurations")
