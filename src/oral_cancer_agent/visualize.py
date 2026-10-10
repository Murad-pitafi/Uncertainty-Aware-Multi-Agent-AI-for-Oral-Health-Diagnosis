"""
Prediction galleries for the oral cancer agent: test images with the true class, the
predicted class, the calibrated confidence and a Grad-CAM heat map of where the model
looked (computed on the CBAM-refined feature map, for the predicted class).

Writes to <out-dir>/eval/gallery/ (NOT to results/):
  gallery_correct.png   up to N correct predictions per class (most confident first)
  gallery_errors.png    up to N mistakes per true class (most confident mistakes first)
  gallery_index.csv     which test image is in which panel

The images belong to a CC BY-NC-ND dataset of patients. Keep these files private;
showing any of them in a paper needs the dataset authors' permission.
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from oral_cancer_agent.data import CLASSES

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def grad_cam(model, x, meta, cls):
    """Grad-CAM (Selvaraju et al., 2017): weights = spatially averaged gradients of the class score."""
    model.eval()
    with torch.enable_grad():
        f, _ = model.attention(model.features(x))
        f.retain_grad()
        z = F.adaptive_avg_pool2d(f, 1).flatten(1)
        if model.meta is not None:
            m = meta if meta is not None and meta.numel() else torch.zeros(x.size(0), model.n_meta, device=x.device)
            z = torch.cat([z, model.meta(m)], 1)
        score = model.head(z)[torch.arange(x.size(0)), cls].sum()
        model.zero_grad(set_to_none=True)
        score.backward()
        w = f.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * f).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.flatten(1).min(1)[0][:, None, None]
    return (cam / cam.flatten(1).max(1)[0].clamp_min(1e-8)[:, None, None]).detach().cpu().numpy()


def _overlay(img, cam):
    import matplotlib.cm as cm
    heat = cm.jet(cam)[..., :3]
    return np.clip(0.55 * img + 0.45 * heat, 0, 1)


def _pick(preds, correct, per_class):
    rows = []
    for k, c in enumerate(CLASSES):
        sub = preds[(preds.true == c) & ((preds.true == preds.pred) == correct)]
        rows.append(sub.sort_values("confidence", ascending=False).head(per_class))
    return pd.concat(rows) if rows else preds.head(0)


def _grid(model, table, sel, tf, device, meta_cols, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if sel.empty:
        return
    cols = max(sel.groupby("true").size().max(), 1)
    present = [c for c in CLASSES if (sel.true == c).any()]
    fig, axes = plt.subplots(len(present) * 2, cols, figsize=(2.1 * cols, 4.3 * len(present)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, c in enumerate(present):
        items = sel[sel.true == c]
        for j, (_, row) in enumerate(items.iterrows()):
            i = int(row["row"])
            img = Image.open(table.loc[i, "cached_path"]).convert("RGB")
            x = tf(img).unsqueeze(0).to(device)
            meta = (torch.tensor(table.loc[i, list(meta_cols)].values.astype("float32"))[None].to(device)
                    if meta_cols else None)
            cam = grad_cam(model, x, meta, torch.tensor([CLASSES.index(row["pred"])], device=device))[0]
            raw = x[0].permute(1, 2, 0).cpu().numpy() * STD + MEAN
            axes[2 * r, j].imshow(np.clip(raw, 0, 1))
            axes[2 * r, j].set_title(f"true {row['true']}\npred {row['pred']} ({row['confidence']:.2f})", fontsize=7,
                                     color="#1a7f37" if row["true"] == row["pred"] else "#c62828")
            axes[2 * r + 1, j].imshow(_overlay(np.clip(raw, 0, 1), cam))
            axes[2 * r + 1, j].set_title("Grad-CAM", fontsize=6)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_galleries(model, table, preds, tf, device, meta_cols, out_dir, per_class=6):
    """table: test rows (reset index) with cached_path; preds: test_predictions with the same row order."""
    gdir = os.path.join(out_dir, "gallery")
    os.makedirs(gdir, exist_ok=True)
    preds = preds.reset_index(drop=True).assign(row=np.arange(len(preds)))
    ok, bad = _pick(preds, True, per_class), _pick(preds, False, per_class)
    _grid(model, table, ok, tf, device, meta_cols, "Correct test predictions (most confident per class)",
          os.path.join(gdir, "gallery_correct.png"))
    _grid(model, table, bad, tf, device, meta_cols, "Errors by true class (most confident mistakes first)",
          os.path.join(gdir, "gallery_errors.png"))
    pd.concat([ok.assign(gallery="correct"), bad.assign(gallery="errors")])[
        ["gallery", "rel_path", "true", "pred", "confidence"]].to_csv(os.path.join(gdir, "gallery_index.csv"),
                                                                      index=False)
    print(f"Prediction galleries saved to {gdir} (private: patient images)")
