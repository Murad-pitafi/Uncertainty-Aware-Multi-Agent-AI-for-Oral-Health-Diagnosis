"""
Trains the oral cancer agent: EfficientNet-B4 + CBAM, four classes
(Healthy, Benign, OPMD, OCA), patient-level split. Target from the proposal: F1 > 0.92.

The split is written to <out-dir>/splits.csv on the first run and reused after that,
so every rerun and every baseline is scored on the same held-out patients.

Training recipe (v2), each part aimed at what run 1 showed: overfitting after
epoch 7 and a weak OCA class with only 91 training images.
  - square-root class-balanced sampling, so rare classes are seen more often
    without the model memorising the 91 OCA photos
  - TrivialAugmentWide + random erasing on top of crop/flip/rotation
  - MixUp / CutMix on half of the batches
  - lower learning rate for the pretrained backbone than for the new head
  - exponential moving average (EMA) of the weights, used for validation and saving
  - gradient clipping
Each can be switched off from the command line for ablations.

Usage:
    python src/oral_cancer_agent/train.py --raw-dir data/oral_cancer_raw --epochs 30
    python src/oral_cancer_agent/train.py --raw-dir data/oral_cancer_raw --epochs 30 --resume
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from tqdm import tqdm

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC)
from oral_cancer_agent.data import (CLASSES, META_COLS, attach_metadata, build_cache,  # noqa: E402
                                    load_prepared, load_table, patient_kfold_split, patient_split,
                                    refresh_patient_ids)
from oral_cancer_agent.model import BACKBONES, OralCancerNet, model_name  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_transforms(img_size, strong=True):
    aug = [
        T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        # phone photos in clinics vary a lot in lighting and white balance
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
    ]
    if strong:
        aug.append(T.TrivialAugmentWide())
    aug += [T.ToTensor(), T.Normalize(MEAN, STD)]
    if strong:
        aug.append(T.RandomErasing(p=0.25, scale=(0.02, 0.12)))
    train = T.Compose(aug)
    evaluate = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train, evaluate


class EMA:
    """Exponential moving average of model weights (BatchNorm buffers copied as-is)."""

    def __init__(self, model, decay):
        import copy
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point and k in msd:
                if "running_" in k or "num_batches" in k:
                    v.copy_(msd[k])
                else:
                    v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)


def mix_batch(x, y, meta=None, alpha=0.4):
    """
    MixUp or CutMix (50/50). Returns mixed images, mixed metadata, both label sets and
    the mixing weight lam; the loss is lam * CE(out, y) + (1 - lam) * CE(out, y[idx]).
    Metadata is mixed with the same lam (for CutMix, lam = share of the kept image area).
    """
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    if np.random.rand() < 0.5:
        x = lam * x + (1 - lam) * x[idx]
    else:
        H, W = x.shape[2:]
        rh, rw = int(H * np.sqrt(1 - lam)), int(W * np.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)
        y0, y1 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
        x0, x1 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[idx, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    if meta is not None and meta.numel():
        meta = lam * meta + (1 - lam) * meta[idx]
    return x, meta, y, y[idx], lam


class OralImages(Dataset):
    """Yields (image, metadata vector, label). Metadata is an empty vector when not used."""

    def __init__(self, table, transform, meta_cols=None):
        self.paths = table["cached_path"].tolist()
        self.labels = table["label_idx"].tolist()
        self.meta = (torch.tensor(table[list(meta_cols)].values, dtype=torch.float32) if meta_cols
                     else torch.zeros(len(table), 0))
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.meta[i], self.labels[i]


def prepare_data(args):
    """
    Load images (prepared cache if present, else raw data + build the cache), recover the
    real patient IDs from the dataset's CSVs, then split by PATIENT: a single
    train/val/test split, or fold `--fold` of `--cv-folds` cross-validation.
    The split is recomputed deterministically from the seed every run.
    """
    os.makedirs(args.out_dir, exist_ok=True)
    table = load_prepared(args.cache_dir, args.cache_size, crop_cavity=not args.no_crop)
    if table is None:
        table = load_table(args.raw_dir, args.image_col, args.patient_col, args.label_col)
        table["split"] = "unassigned"   # cache first: a patient-ID problem must not waste the download
        table = build_cache(table, args.raw_dir, args.cache_dir, size=args.cache_size,
                            crop_cavity=not args.no_crop, workers=max(1, args.num_workers * 2))
    if getattr(args, "prepare_only", False):
        return table
    table = refresh_patient_ids(table, args.raw_dir, args.patient_col, args.image_col,
                                allow_image_split=args.allow_image_split)
    if getattr(args, "meta", False):
        table = attach_metadata(table, args.raw_dir)
    if args.cv_folds:
        table = patient_kfold_split(table, args.cv_folds, args.fold, args.val_frac, args.seed)
        print(f"Cross-validation fold {args.fold + 1}/{args.cv_folds} (patient-level, stratified)")
    else:
        table = patient_split(table, args.test_frac, args.val_frac, args.seed)
    table.drop(columns=[c for c in ("image_path", "cached_path") if c in table]).to_csv(
        os.path.join(args.out_dir, "splits.csv"), index=False)
    summary = table.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    print(summary.to_string())
    print(table.groupby("split")["patient_id"].nunique().rename("patients").to_string())
    return table


def add_data_args(ap):
    """Arguments shared by train.py and evaluate.py, so both rebuild the identical split."""
    ap.add_argument("--raw-dir", default="data/oral_cancer_raw")
    ap.add_argument("--cache-dir", default="data/oral_cancer_cache")
    ap.add_argument("--out-dir", default="checkpoints/oral_cancer")
    ap.add_argument("--image-col", default=None)
    ap.add_argument("--patient-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--no-crop", action="store_true", help="Use full photos, not the oral-cavity crop")
    ap.add_argument("--cache-size", type=int, default=512)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv-folds", type=int, default=0, help="e.g. 5 for 5-fold patient-level cross-validation")
    ap.add_argument("--fold", type=int, default=0, help="Which fold (0-based) when --cv-folds is set")
    ap.add_argument("--allow-image-split", action="store_true",
                    help="Proceed even if patient IDs cannot be recovered (NOT valid for reporting)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--meta", action="store_true",
                    help="Fuse patient metadata (age, sex, smoking, betel quid, alcohol) with the image")


def class_weights(labels, n):
    counts = np.bincount(labels, minlength=n).astype(float)
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    logits, labels = [], []
    for x, m, y in loader:
        with torch.autocast(device.type, enabled=amp):
            out = model(x.to(device, non_blocking=True), m.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def main():
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    ap.add_argument("--img-size", type=int, default=380, help="380 = EfficientNet-B4 native; 448/512 for more detail")
    ap.add_argument("--backbone", choices=BACKBONES, default="efficientnet_b4")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=10, help="Early stop after N epochs without val F1 gain")
    ap.add_argument("--head-lr-mult", type=float, default=5.0, help="Head/attention LR = lr x this")
    ap.add_argument("--ema", type=float, default=0.998, help="EMA decay (~4-epoch window at batch 16); 0 disables")
    ap.add_argument("--mix-prob", type=float, default=0.5, help="Share of batches with MixUp/CutMix; 0 disables")
    ap.add_argument("--sampler", choices=["sqrt", "none"], default="sqrt",
                    help="sqrt = sample classes in proportion to sqrt(count); none = plain shuffle + weighted loss")
    ap.add_argument("--no-strong-aug", action="store_true", help="Drop TrivialAugment and random erasing")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help="Build split + cache, then stop")
    args = ap.parse_args()

    seed_everything(args.seed)
    table = prepare_data(args)
    if args.prepare_only:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if amp else " -- training on CPU is impractical"))

    tf_train, tf_eval = make_transforms(args.img_size, strong=not args.no_strong_aug)
    tr, va = table[table.split == "train"], table[table.split == "val"]
    meta_cols = META_COLS if args.meta else None
    name = model_name(args.backbone, len(meta_cols or []), args.img_size)
    print(f"Model: {name}")
    loader_kw = dict(num_workers=args.num_workers, pin_memory=amp,
                     persistent_workers=False, timeout=600 if args.num_workers > 0 else 0)
    if args.sampler == "sqrt":
        counts = np.bincount(tr.label_idx.values, minlength=len(CLASSES)).astype(float)
        weights = (1.0 / np.sqrt(np.maximum(counts, 1)))[tr.label_idx.values]
        sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), num_samples=len(tr),
                                        replacement=True, generator=torch.Generator().manual_seed(args.seed))
        train_loader = DataLoader(OralImages(tr, tf_train, meta_cols), batch_size=args.batch_size, sampler=sampler,
                                  drop_last=True, **loader_kw)
    else:
        train_loader = DataLoader(OralImages(tr, tf_train, meta_cols), batch_size=args.batch_size, shuffle=True,
                                  drop_last=True, **loader_kw)
    val_loader = DataLoader(OralImages(va, tf_eval, meta_cols), batch_size=args.batch_size * 2, **loader_kw)

    last_path = os.path.join(args.out_dir, "last.pt")
    ck = None
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck.get("epochs", args.epochs) != args.epochs:
            print(f"Keeping the original schedule of {ck['epochs']} epochs (the LR schedule depends on it).")
            args.epochs = ck["epochs"]

    model = OralCancerNet(num_classes=len(CLASSES), pretrained=not args.no_pretrained,
                          backbone=args.backbone, n_meta=len(meta_cols or [])).to(device)
    # with the sqrt sampler the classes are already rebalanced, so the loss stays unweighted
    loss_w = None if args.sampler == "sqrt" else class_weights(tr.label_idx.values, len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=loss_w, label_smoothing=args.label_smoothing)
    head_params = list(model.attention.parameters()) + list(model.head.parameters())
    if model.meta is not None:
        head_params += list(model.meta.parameters())
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr, args.lr * args.head_lr_mult],
        total_steps=args.epochs * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=amp)
    ema = EMA(model, args.ema) if args.ema > 0 else None

    best_path = os.path.join(args.out_dir, "best.pt")
    log_path = os.path.join(args.out_dir, "train_log.csv")
    start_epoch, best_f1, stale = 1, -1.0, 0

    if ck is not None:
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema") is not None:
            ema.module.load_state_dict(ck["ema"])
        start_epoch, best_f1, stale = ck["epoch"] + 1, ck["best_f1"], ck["stale"]
        print(f"Resumed at epoch {start_epoch} (best val macro-F1 so far {best_f1:.4f})")
    elif args.resume:
        print("No last.pt found; starting fresh.")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        for x, m, y in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            x, m, y = (x.to(device, non_blocking=True), m.to(device, non_blocking=True),
                       y.to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            mixed = args.mix_prob > 0 and np.random.rand() < args.mix_prob
            if mixed:
                x, m, ya, yb, lam = mix_batch(x, y, m)
            with torch.autocast(device.type, enabled=amp):
                out = model(x, m)
                loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb) if mixed else criterion(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            running += loss.item() * x.size(0)
            seen += x.size(0)

        eval_model = ema.module if ema is not None else model
        logits, labels = predict(eval_model, val_loader, device, amp)
        preds = logits.argmax(1).numpy()
        val_f1 = f1_score(labels.numpy(), preds, average="macro")
        val_acc = (preds == labels.numpy()).mean()
        val_loss = nn.functional.cross_entropy(logits, labels).item()
        print(f"Epoch {epoch:02d}/{args.epochs} ({time.time() - t0:.0f}s) | "
              f"train_loss={running / seen:.4f} | val_loss={val_loss:.4f} "
              f"val_acc={val_acc:.4f} val_macroF1={val_f1:.4f}")

        with open(log_path, "a") as f:
            if epoch == 1 and not args.resume:
                f.write("epoch,train_loss,val_loss,val_acc,val_macro_f1\n")
            f.write(f"{epoch},{running / seen:.5f},{val_loss:.5f},{val_acc:.5f},{val_f1:.5f}\n")

        if val_f1 > best_f1:
            best_f1, stale = val_f1, 0
            torch.save({"model": eval_model.state_dict(), "classes": CLASSES, "img_size": args.img_size,
                        "epoch": epoch, "val_macro_f1": val_f1, "recipe": "v3",
                        "backbone": args.backbone, "meta_cols": meta_cols, "model_name": name}, best_path)
            print(f"  -> new best (val macro-F1 {val_f1:.4f}) saved to {best_path}")
        else:
            stale += 1

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "ema": ema.module.state_dict() if ema is not None else None,
                    "epoch": epoch, "epochs": args.epochs, "best_f1": best_f1, "stale": stale}, last_path)

        if stale >= args.patience:
            print(f"Early stop: no val F1 gain for {args.patience} epochs.")
            break

    with open(os.path.join(args.out_dir, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"\nTraining done. Best val macro-F1: {best_f1:.4f}")
    print("Next: python src/oral_cancer_agent/evaluate.py  (test set, calibration, figures)")


if __name__ == "__main__":
    main()
