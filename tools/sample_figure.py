"""Sample photographs for the paper: one decided and one referred photograph per class.

Runs on Kaggle (or wherever the private 512 px cache is attached). Picks, for each class,
  top row    : a photograph C1 classified correctly with confidence >= 0.7 (decided by the agent)
  bottom row : a photograph with confidence < 0.7 (referred to a clinician)
from C1's out-of-fold predictions, and writes results/paper/fig_samples.png.
The output contains dataset images (CC BY-NC-ND): keep it private, use it only in the manuscript.

    PYTHONPATH=src:tools python tools/sample_figure.py --input-root /kaggle/input
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from vlm_eval import find_cache, hkey  # noqa: E402

C = ["Healthy", "Benign", "OPMD", "OCA"]
NAME = {"Healthy": "Healthy", "Benign": "Benign", "OPMD": "OPMD", "OCA": "Oral cancer"}
GAMMA = 0.7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--model", default="dinov2_b_lora_meta_448")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/paper/fig_samples.png")
    a = ap.parse_args()

    t = find_cache(a.input_root)
    t["image_hash"] = t["rel_path"].map(hkey)
    fs = glob.glob(f"results/oral_cancer/{a.model}/*/oof_predictions.csv")
    if not fs:
        raise SystemExit(f"no out-of-fold predictions for {a.model} under results/oral_cancer")
    oof = pd.concat(pd.read_csv(f) for f in fs).drop_duplicates("image_hash")
    d = t.merge(oof, on="image_hash")
    assert len(d) > 2900, f"only {len(d)} photographs matched the predictions"
    rng = np.random.default_rng(a.seed)

    picks = []
    for row, rule in enumerate([lambda x: (x.pred == x.true) & (x.confidence >= GAMMA),
                                lambda x: x.confidence < GAMMA]):
        for c in C:
            cand = d[(d.true == c) & rule(d)]
            if row == 1 and (cand.pred != c).any():   # prefer a referred photograph the agent got wrong
                cand = cand[cand.pred != c]
            picks.append(cand.iloc[rng.integers(len(cand))])

    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 9})
    fig, axs = plt.subplots(2, 4, figsize=(6.5, 3.9))
    for ax, p in zip(axs.flat, picks):
        ax.imshow(Image.open(p.cached_path).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(f"Agent: {NAME[p.pred]}, {p.confidence:.2f}", labelpad=3)
    for j, c in enumerate(C):
        axs[0, j].set_title(NAME[c], pad=4)
    axs[0, 0].set_ylabel("Decided", labelpad=6); axs[1, 0].set_ylabel("Referred", labelpad=6)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=300, bbox_inches="tight"); plt.close(fig)
    pd.DataFrame(picks)[["image_hash", "true", "pred", "confidence"]].to_csv(a.out.replace(".png", ".csv"), index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
