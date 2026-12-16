"""
Frozen foundation-model features for every photograph (no training), for the classical-ML comparison
(logistic regression, random forest, SVM, kNN, XGBoost, LightGBM) and the image- vs patient-split test.

    python tools/extract_features.py --backbones dinov2_b,dinov3_b --img-size 448

Writes results/features/<backbone>_<size>.npz with
    feat (N, D) float16  -- mean of the photograph and its mirror image, class token, L2-normalised later
    image_hash, patient_hash, label, and the five risk factors (age, male, smoking, betel_quid, alcohol).
Hashes match those of the out-of-fold prediction files, so the patient folds are taken from there.
The features describe restricted images: keep the output private, like the model weights.
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from oral_cancer_agent.data import META_COLS, attach_metadata, load_prepared, refresh_patient_ids  # noqa: E402
from oral_cancer_agent.foundation import FOUNDATION, load_backbone  # noqa: E402
from oral_cancer_agent.train import OralImages, make_transforms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", default="dinov2_b,dinov3_b")
    ap.add_argument("--img-size", type=int, default=448)
    ap.add_argument("--raw-dir", default="data/oral_cancer_raw")
    ap.add_argument("--cache-dir", default="data/oral_cancer_cache")
    ap.add_argument("--cache-size", type=int, default=512)
    ap.add_argument("--out", default="results/features")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    table = load_prepared(args.cache_dir, args.cache_size)
    if table is None:
        raise SystemExit(f"no prepared cache under {args.cache_dir}")
    table = refresh_patient_ids(table, args.raw_dir, None, None)
    table = attach_metadata(table, args.raw_dir)
    table = table.reset_index(drop=True)
    stem = lambda r: os.path.splitext(os.path.basename(str(r)))[0].lower()  # noqa: E731
    image_hash = np.array([hashlib.sha1(stem(r).encode()).hexdigest()[:12] for r in table.rel_path])
    patient_hash = np.array([hashlib.sha1(str(p).encode()).hexdigest()[:12] for p in table.patient_id])
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for name in [b for b in args.backbones.split(",") if b]:
        try:
            module, dim = load_backbone(name, args.img_size, pretrained=True)
        except Exception as e:  # e.g. gated weights without an accepted licence
            print(f"{name}: cannot load ({type(e).__name__}: {str(e)[:200]}); skipped")
            continue
        module = module.to(device).eval()
        norm = FOUNDATION[name][2:4]
        _, tf = make_transforms(args.img_size, norm=norm)
        feats = []
        for flip in (False, True):
            t = tf
            if flip:
                from torchvision import transforms as T
                t = T.Compose([*tf.transforms[:-2], T.RandomHorizontalFlip(p=1.0), *tf.transforms[-2:]])
            loader = DataLoader(OralImages(table, t, None), batch_size=args.batch_size, num_workers=args.workers)
            out = []
            with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                for x, _, _ in loader:
                    out.append(module(x.to(device)).float().cpu())
            feats.append(torch.cat(out))
        f = ((feats[0] + feats[1]) / 2).numpy().astype(np.float16)
        path = os.path.join(args.out, f"{name}_{args.img_size}.npz")
        np.savez_compressed(path, feat=f, image_hash=image_hash, patient_hash=patient_hash,
                            label=np.array([str(v) for v in table.label], dtype="U16"),
                            meta=table[META_COLS].values.astype(np.float32), meta_cols=np.array(META_COLS))
        print(f"{name}: {f.shape} -> {path}")


if __name__ == "__main__":
    main()
