"""Figures for paper v13 -> paper/overleaf/figures/v13_*.png (from results/ only)."""
import glob, os, re
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, precision_score, recall_score, confusion_matrix

OUT = os.environ.get("FIG_OUT", "paper/overleaf/figures"); os.makedirs(OUT, exist_ok=True)
C = ["Healthy", "Benign", "OPMD", "OCA"]; CL = {"Healthy": "Healthy", "Benign": "Benign", "OPMD": "OPMD", "OCA": "Oral cancer"}
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]; INK = "#1f1f1d"; INK2 = "#52514e"; GRID = "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
M = [("C1", "DINOv2-B\nLoRA", "dinov2_b_lora_meta_448"), ("C6", "DINOv2-B\nfull FT", "dinov2_b_full_meta_448"),
     ("C9", "DINOv3-B\nLoRA", "dinov3_b_lora_meta_448"), ("C5", "ViT-B/16\nLoRA", "vit_b_lora_meta_384"), ("C7", "ViT-B/16\nfull FT", "vit_b_full_meta_384"),
     ("C8", "ConvNeXt-V2\nfull FT", "convnextv2_b_full_meta_384"), ("C3", "BiomedCLIP\nLoRA", "biomedclip_lora_meta_224"), ("D1", "C1 + colour-\nsafe aug.", "dinov2_b_lora_meta_448_cs"),
     ("D2", "D1 + GCE\nloss", "dinov2_b_lora_meta_448_cs_gce"), ("D3", "D1 + lesion\nguidance", "dinov2_b_lora_meta_448_cs_lesion")]


def load(name):
    fs = glob.glob(f"results/oral_cancer/{name}/*/oof_predictions.csv")
    return pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("image_hash") if fs else None


SHORT = {"C1": "DINOv2\nLoRA", "C6": "DINOv2\nfull", "C9": "DINOv3\nLoRA", "C5": "ViT\nLoRA", "C7": "ViT\nfull", "C8": "CNN\nfull", "C3": "Biomed\nCLIP", "D1": "Colour-\nsafe", "D2": "GCE\nloss", "D3": "Lesion\nguided"}
# 1. model comparison (accuracy, precision, recall, AUC)
rows = []
for k, lab, nm in M:
    d = load(nm)
    if d is None or len(d) < 3000:
        continue
    P = d[[f"p_{c}" for c in C]].values; y = d.true.map(C.index).values; pr = P.argmax(1)
    rows.append((f"{k}\n{SHORT[k]}", (pr == y).mean(), precision_score(y, pr, average="macro"), recall_score(y, pr, average="macro"),
                 roc_auc_score(y, P, multi_class="ovr")))
T = pd.DataFrame(rows, columns=["m", "Accuracy", "Macro precision", "Macro recall", "Macro AUC"])
fig, ax = plt.subplots(figsize=(6.5, 3.0))
x = np.arange(len(T)); w = 0.2
for i, mt in enumerate(T.columns[1:]):
    ax.bar(x + (i - 1.5) * w, T[mt], w * 0.88, color=COL[i], label=mt)
ax.set_xticks(x); ax.set_xticklabels(T.m); ax.set_ylim(0, 1.0); ax.set_ylabel("Score"); ax.grid(axis="x", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
fig.savefig(f"{OUT}/v13_model_comparison.png"); plt.close(fig)

# 2. ROC per class for C1 + oral cancer ROC C1 vs C6
d = load("dinov2_b_lora_meta_448"); P = d[[f"p_{c}" for c in C]].values; y = d.true.map(C.index).values
d6 = load("dinov2_b_full_meta_448"); P6 = d6[[f"p_{c}" for c in C]].values; y6 = d6.true.map(C.index).values
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.2))
for ax in axs:
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.9, ls=(0, (3, 3))); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
for i, c in enumerate(C):
    f, t, _ = roc_curve(y == i, P[:, i]); axs[0].plot(f, t, color=COL[i], lw=1.8, label=f"{CL[c]} (AUC {roc_auc_score(y == i, P[:, i]):.3f})")
axs[0].set_title("(a) C1, each class against the rest", loc="left"); axs[0].legend(loc="lower right")
for (PP, yy, lab, col) in [(P, y, "C1 DINOv2-B + LoRA", COL[0]), (P6, y6, "C6 DINOv2-B full fine-tuning", COL[1])]:
    f, t, _ = roc_curve(yy == 3, PP[:, 3]); axs[1].plot(f, t, color=col, lw=1.8, label=f"{lab.split()[0]} (AUC {roc_auc_score(yy == 3, PP[:, 3]):.3f})")
axs[1].axvline(0.10, color=INK2, lw=0.8, ls=":"); axs[1].text(0.11, 0.05, "90% specificity", color=INK2)
axs[1].set_title("(b) Oral cancer against all others", loc="left"); axs[1].legend(loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/v13_roc.png"); plt.close(fig)

# 3. training curves (C1 configuration; seed-7 run logs training accuracy)
pat = re.compile(r"Epoch (\d+)/\d+ .*?train_loss=([\d.]+) \| val_loss=([\d.]+) val_acc=([\d.]+).*?train_acc=([\d.]+)")
cs = []
for f in sorted(glob.glob("results/paper/v13/train_logs/C1s7_fold*_train.txt")):
    recs = [tuple(map(float, m)) for m in pat.findall(open(f).read())]
    cs.append(np.array(recs))
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9))
L = max(e for e in range(1, 60) if sum(len(a) >= e for a in cs) >= 3); ep = np.arange(1, L + 1)
mean = lambda col: np.array([np.mean([a[e - 1, col] for a in cs if len(a) >= e]) for e in ep])
for a in cs:
    axs[0].plot(a[:, 0], a[:, 1], color=COL[0], lw=0.8, alpha=.3); axs[0].plot(a[:, 0], a[:, 2], color=COL[1], lw=0.8, alpha=.3)
    axs[1].plot(a[:, 0], a[:, 4], color=COL[0], lw=0.8, alpha=.3); axs[1].plot(a[:, 0], a[:, 3], color=COL[1], lw=0.8, alpha=.3)
    b = int(np.argmax(a[:, 3])); axs[1].plot(a[b, 0], a[b, 3], "o", ms=5, mfc="white", mec=INK, mew=1.1, zorder=5)
axs[0].plot(ep, mean(1), color=COL[0], lw=2.1, label="Training"); axs[0].plot(ep, mean(2), color=COL[1], lw=2.1, label="Validation")
axs[1].plot(ep, mean(4), color=COL[0], lw=2.1, label="Training"); axs[1].plot(ep, mean(3), color=COL[1], lw=2.1, label="Validation")
axs[1].plot([], [], "o", ms=5, mfc="white", mec=INK, mew=1.1, ls="none", label="Epoch kept")
axs[0].set_title("(a) Loss", loc="left"); axs[0].set_xlabel("Epoch"); axs[0].set_ylabel("Cross-entropy loss")
axs[1].set_title("(b) Accuracy (four classes)", loc="left"); axs[1].set_xlabel("Epoch"); axs[1].set_ylabel("Accuracy")
axs[0].legend(); axs[1].legend(loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/v13_curves.png"); plt.close(fig)

# 4. confusion matrix C1 (counts, row-normalised colour)
cm = confusion_matrix(y, P.argmax(1)); rn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.6, 3.2))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cde0f6", "#7fb0ea", "#2a78d6", "#174a8a"])
ax.imshow(rn, cmap=cmap, vmin=0, vmax=1); ax.grid(False)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{cm[i, j]}\n{rn[i, j]:.0%}", ha="center", va="center", color="white" if rn[i, j] > 0.55 else INK)
ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels([CL[c] for c in C])
ax.set_yticklabels([CL[c] for c in C]); ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
for s in ax.spines.values(): s.set_visible(False)
fig.savefig(f"{OUT}/v13_confusion.png"); plt.close(fig)

# 5. referral: accuracy on decided cases vs share decided
conf = P.max(1); ok = P.argmax(1) == y
g = np.linspace(0.3, 0.95, 66)
cov = [(conf >= t).mean() for t in g]; acc = [ok[conf >= t].mean() for t in g]; accr = [ok[conf < t].mean() if (conf < t).any() else np.nan for t in g]
fig, ax = plt.subplots(figsize=(4.6, 3.3))
ax.plot(cov, acc, color=COL[0], lw=2, label="Decided by the agent")
ax.plot(cov, accr, color=COL[1], lw=2, label="Referred to a clinician")
for t, mk in [(0.7, "o"), (0.8, "s")]:
    cv, a, ar = (conf >= t).mean(), ok[conf >= t].mean(), ok[conf < t].mean()
    ax.plot(cv, a, mk, ms=6, mfc="white", mec=COL[0], mew=1.5); ax.plot(cv, ar, mk, ms=6, mfc="white", mec=COL[1], mew=1.5)
    ax.annotate(f"γ = {t}: {cv:.0%} decided", (cv, a), xytext=(cv - 0.02, a + 0.035), color=INK2, ha="right")
ax.axhline(ok.mean(), color=INK2, lw=0.8, ls=":"); ax.text(0.17, ok.mean() + 0.008, f"accuracy on all cases: {ok.mean():.3f}", ha="right", color=INK2)
ax.set_xlabel("Share of photographs decided (coverage)"); ax.set_ylabel("Four-class accuracy")
ax.set_xlim(0.15, 1.0); ax.set_ylim(0.4, 1.0); ax.invert_xaxis(); ax.legend(loc="lower right")
fig.savefig(f"{OUT}/v13_referral.png"); plt.close(fig)
print("figures written:", sorted(os.path.basename(p) for p in glob.glob(f"{OUT}/v13_*.png")))
