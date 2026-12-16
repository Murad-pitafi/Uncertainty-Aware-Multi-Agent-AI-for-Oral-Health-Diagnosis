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
from oral_cancer_agent.foundation import FOUNDATION, FoundationNet, is_foundation, norm_for  # noqa: E402
from oral_cancer_agent.model import BACKBONES, OralCancerNet, model_name  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ShadesOfGray:
    """Colour constancy (Finlayson & Trezzi 2004, Minkowski p=6): removes the colour cast of the
    phone camera / room light, so the model compares tissue colour rather than lighting."""

    def __init__(self, p=6):
        self.p = p

    def __call__(self, img):
        a = np.asarray(img, dtype=np.float32)
        illum = np.power(np.mean(np.power(a, self.p), axis=(0, 1)), 1.0 / self.p) + 1e-6
        a = a * (illum.mean() / illum)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


class JointGeometry:
    """The same random crop / flip / rotation for the photo and its lesion mask, then colour
    jitter (photo only). Returns (normalised image tensor, mask tensor in [0, 1])."""

    def __init__(self, img_size, mean, std, scale=(0.7, 1.0), jitter=0.15):
        self.size, self.scale = img_size, scale
        self.jitter = T.ColorJitter(brightness=jitter, contrast=jitter)
        self.to_img = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    def __call__(self, img, mask):
        import torchvision.transforms.functional as F
        i, j, h, w = T.RandomResizedCrop.get_params(img, self.scale, (0.85, 1.15))
        img = F.resized_crop(img, i, j, h, w, [self.size, self.size], antialias=True)
        mask = F.resized_crop(mask, i, j, h, w, [self.size, self.size], antialias=True)
        if random.random() < 0.5:
            img, mask = F.hflip(img), F.hflip(mask)
        ang = random.uniform(-15, 15)
        img, mask = F.rotate(img, ang), F.rotate(mask, ang)
        return self.to_img(self.jitter(img)), F.to_tensor(mask)


def make_transforms(img_size, strong=True, norm=None, aug_mode="standard", color_constancy=False):
    """standard  = crop/flip/rotate + colour jitter (+ TrivialAugment and random erasing if strong).
    colorsafe = crop/flip/rotate + brightness/contrast only: no hue/saturation shifts, no TrivialAugment
                (posterize/solarize/equalize), no erasing -- lesion colour (white/red patches) is diagnostic."""
    mean, std = norm or (MEAN, STD)
    cc = [ShadesOfGray()] if color_constancy else []
    evaluate = T.Compose(cc + [T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(mean, std)])
    if aug_mode == "colorsafe":
        train = T.Compose(cc + [T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
                                T.RandomHorizontalFlip(), T.RandomRotation(15),
                                T.ColorJitter(brightness=0.15, contrast=0.15), T.ToTensor(), T.Normalize(mean, std)])
        return train, evaluate
    aug = cc + [
        T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        # phone photos in clinics vary a lot in lighting and white balance
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
    ]
    if strong:
        aug.append(T.TrivialAugmentWide())
    aug += [T.ToTensor(), T.Normalize(mean, std)]
    if strong:
        aug.append(T.RandomErasing(p=0.25, scale=(0.02, 0.12)))
    train = T.Compose(aug)
    return train, evaluate


class EMA:
    """Exponential moving average of model weights (BatchNorm buffers copied as-is)."""

    def __init__(self, model, decay):
        import copy
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        # a frozen foundation backbone never changes, so only its trainable tensors are averaged
        self.keys = set(model.trainable_state_dict()) if hasattr(model, "trainable_state_dict") else None
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if self.keys is not None and k not in self.keys:
                continue
            if v.dtype.is_floating_point and k in msd:
                if "running_" in k or "num_batches" in k:
                    v.copy_(msd[k])
                else:
                    v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)


def mix_batch(x, y, meta=None, alpha=0.4, mode="both", mask=None):
    """
    MixUp or CutMix (50/50). Returns mixed images, mixed metadata, both label sets and
    the mixing weight lam; the loss is lam * CE(out, y) + (1 - lam) * CE(out, y[idx]).
    Metadata is mixed with the same lam (for CutMix, lam = share of the kept image area).
    """
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    if mode == "mixup" or np.random.rand() < 0.5:
        x = lam * x + (1 - lam) * x[idx]
        if mask is not None:
            mask = lam * mask + (1 - lam) * mask[idx]
    else:
        H, W = x.shape[2:]
        rh, rw = int(H * np.sqrt(1 - lam)), int(W * np.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)
        y0, y1 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
        x0, x1 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[idx, :, y0:y1, x0:x1]
        if mask is not None:
            mask = mask.clone()
            mask[:, :, y0:y1, x0:x1] = mask[idx, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    if meta is not None and meta.numel():
        meta = lam * meta + (1 - lam) * meta[idx]
    if mask is not None:
        return x, meta, y, y[idx], lam, mask
    return x, meta, y, y[idx], lam


class OralImages(Dataset):
    """Yields (image, metadata vector, label). Metadata is an empty vector when not used."""

    def __init__(self, table, transform, meta_cols=None, mask_dir=None, joint=None, pre=None):
        """mask_dir + joint: also yield the lesion mask, transformed together with the photo (training only).
        pre: photo-only step before `joint` (colour constancy)."""
        self.mask_dir, self.joint, self.pre = mask_dir, joint, pre
        self.paths = table["cached_path"].tolist()
        self.labels = table["label_idx"].tolist()
        self.meta = (torch.tensor(table[list(meta_cols)].values, dtype=torch.float32) if meta_cols
                     else torch.zeros(len(table), 0))
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.joint is None:
            return self.transform(img), self.meta[i], self.labels[i]
        from oral_cancer_agent.lesion_masks import mask_path
        mp = mask_path(self.mask_dir, self.paths[i])
        known = os.path.exists(mp)
        mask = Image.open(mp).convert("L") if known else Image.new("L", img.size, 0)
        if mask.size != img.size:
            mask = mask.resize(img.size, Image.BILINEAR)
        if self.pre is not None:
            img = self.pre(img)
        x, m = self.joint(img, mask)
        if not known:
            m = torch.full_like(m, -1000.0)   # no usable mask: excluded from the lesion loss (see training loop)
        return x, self.meta[i], self.labels[i], m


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
    ap.add_argument("--seed", type=int, default=42, help="Patient folds/splits (keep fixed to compare models)")
    ap.add_argument("--init-seed", type=int, default=None,
                    help="Weight init, sampling and augmentation seed; default = --seed. Change only this for seed repeats")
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
    ap.add_argument("--backbone", choices=list(BACKBONES) + list(FOUNDATION), default="efficientnet_b4")
    ap.add_argument("--adapter", choices=["lora", "dora", "adalora", "full"], default="lora",
                    help="Foundation backbones only: how the frozen backbone is adapted")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--layer-decay", type=float, default=0.75,
                    help="--adapter full: LR of each block = lr * layer_decay^(blocks above it)")
    ap.add_argument("--drop-path", type=float, default=0.1, help="--adapter full: stochastic depth rate")
    ap.add_argument("--grad-ckpt", action="store_true", help="Gradient checkpointing (large backbones on a T4)")
    ap.add_argument("--select", choices=["f1", "acc"], default="f1",
                    help="Validation metric for early stopping and the saved checkpoint")
    ap.add_argument("--sampler-power", type=float, default=0.5,
                    help="Class sampling weight = count^-power (0.5 = sqrt balancing, 0.25 milder, 0 = natural)")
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
    ap.add_argument("--aug", choices=["standard", "colorsafe"], default="standard",
                    help="colorsafe: geometry + brightness/contrast only (keeps lesion colour)")
    ap.add_argument("--color-constancy", action="store_true", help="Shades-of-Gray white balance, train AND test")
    ap.add_argument("--mix-mode", choices=["both", "mixup"], default="both",
                    help="mixup = no CutMix (CutMix can cut the lesion out while keeping its label)")
    ap.add_argument("--loss", choices=["ce", "gce"], default="ce",
                    help="gce = generalized cross-entropy (Zhang & Sabuncu 2018), robust to noisy labels")
    ap.add_argument("--gce-q", type=float, default=0.7)
    ap.add_argument("--lesion-aux", type=float, default=0.0,
                    help="Weight of an auxiliary lesion-mask loss on the ViT patch tokens (training only; 0 = off)")
    ap.add_argument("--mask-dir", default="data/lesion_masks", help="Lesion masks from oral_cancer_agent.lesion_masks")
    ap.add_argument("--name-suffix", default="", help="Appended to the model name, e.g. _cs (keeps result folders apart)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help="Build split + cache, then stop")
    args = ap.parse_args()

    seed_everything(args.seed if args.init_seed is None else args.init_seed)
    table = prepare_data(args)
    if args.prepare_only:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if amp else " -- training on CPU is impractical"))

    norm = norm_for(args.backbone)
    tf_train, tf_eval = make_transforms(args.img_size, strong=not args.no_strong_aug, norm=norm,
                                        aug_mode=args.aug, color_constancy=args.color_constancy)
    if args.lesion_aux > 0:
        if not os.path.isdir(args.mask_dir) or not os.listdir(args.mask_dir):
            raise SystemExit(f"--lesion-aux needs masks in {args.mask_dir}: run python -m oral_cancer_agent.lesion_masks")
        if args.mix_mode != "mixup":
            print("--lesion-aux: CutMix off (mixup only), so masks stay aligned with the mixed labels")
            args.mix_mode = "mixup"
    joint_kw = (dict(mask_dir=args.mask_dir, joint=JointGeometry(args.img_size, *norm),
                     pre=ShadesOfGray() if args.color_constancy else None) if args.lesion_aux > 0 else {})
    tr, va = table[table.split == "train"], table[table.split == "val"]
    meta_cols = META_COLS if args.meta else None
    name = (f"{args.backbone}_{args.adapter}{'_meta' if meta_cols else ''}_{args.img_size}" if is_foundation(args.backbone)
            else model_name(args.backbone, len(meta_cols or []), args.img_size)) + args.name_suffix
    print(f"Model: {name}")
    loader_kw = dict(num_workers=args.num_workers, pin_memory=amp,
                     persistent_workers=False, timeout=600 if args.num_workers > 0 else 0)
    if args.sampler == "sqrt":
        counts = np.bincount(tr.label_idx.values, minlength=len(CLASSES)).astype(float)
        weights = (np.maximum(counts, 1) ** -args.sampler_power)[tr.label_idx.values]
        sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), num_samples=len(tr),
                                        replacement=True, generator=torch.Generator().manual_seed(args.seed if args.init_seed is None else args.init_seed))
        train_loader = DataLoader(OralImages(tr, tf_train, meta_cols, **joint_kw), batch_size=args.batch_size, sampler=sampler,
                                  drop_last=True, **loader_kw)
    else:
        train_loader = DataLoader(OralImages(tr, tf_train, meta_cols, **joint_kw), batch_size=args.batch_size, shuffle=True,
                                  drop_last=True, **loader_kw)
    val_loader = DataLoader(OralImages(va, tf_eval, meta_cols), batch_size=args.batch_size * 2, **loader_kw)

    last_path = os.path.join(args.out_dir, "last.pt")
    ck = None
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck.get("epochs", args.epochs) != args.epochs:
            print(f"Keeping the original schedule of {ck['epochs']} epochs (the LR schedule depends on it).")
            args.epochs = ck["epochs"]

    if is_foundation(args.backbone):
        model = FoundationNet(args.backbone, num_classes=len(CLASSES), img_size=args.img_size,
                              n_meta=len(meta_cols or []), adapter=args.adapter, rank=args.lora_rank,
                              alpha=2 * args.lora_rank, total_steps=args.epochs * len(train_loader),
                              pretrained=not args.no_pretrained, grad_ckpt=args.grad_ckpt,
                              drop_path=args.drop_path, lesion_aux=args.lesion_aux > 0).to(device)
        tr_n, all_n = model.n_trainable()
        print(f"{args.adapter.upper()} on {args.backbone}: {tr_n / 1e6:.2f} M trainable of {all_n / 1e6:.1f} M parameters")
    else:
        model = OralCancerNet(num_classes=len(CLASSES), pretrained=not args.no_pretrained,
                              backbone=args.backbone, n_meta=len(meta_cols or [])).to(device)
    small = (lambda m: m.trainable_state_dict()) if hasattr(model, "trainable_state_dict") else (lambda m: m.state_dict())
    # with the sqrt sampler the classes are already rebalanced, so the loss stays unweighted
    loss_w = None if args.sampler == "sqrt" else class_weights(tr.label_idx.values, len(CLASSES)).to(device)
    if args.loss == "gce":
        def criterion(out, target, q=args.gce_q):
            # (1 - p_y^q) / q: behaves like CE for q -> 0 and like MAE for q = 1; bounded, so a wrong label
            # the model is confident against cannot dominate the gradient
            p = torch.softmax(out.float(), 1).gather(1, target[:, None]).squeeze(1).clamp_min(1e-6)
            return ((1 - p ** q) / q).mean()
    else:
        criterion = nn.CrossEntropyLoss(weight=loss_w, label_smoothing=args.label_smoothing)
    head_params = list(model.attention.parameters()) + list(model.head.parameters())
    if model.meta is not None:
        head_params += list(model.meta.parameters())
    if getattr(model, "aux_head", None) is not None:
        # must sit in the optimizer: GradScaler only unscales and inf-checks optimizer parameters, and an
        # unchecked fp16 overflow here turns the shared gradient-clipping factor into NaN for every weight
        head_params += list(model.aux_head.parameters())
    if getattr(model, "adapter", None) == "full":
        groups = model.layer_groups(args.lr, args.layer_decay)
        for g in groups:
            g["weight_decay"] = 0.0 if g.pop("no_wd") else args.weight_decay
        groups.append({"params": head_params, "lr": args.lr * args.head_lr_mult, "weight_decay": args.weight_decay})
    else:
        groups = [{"params": [p for p in model.features.parameters() if p.requires_grad], "lr": args.lr},
                  {"params": head_params, "lr": args.lr * args.head_lr_mult}]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups],
        total_steps=args.epochs * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=amp)
    ema = EMA(model, args.ema) if args.ema > 0 else None

    best_path = os.path.join(args.out_dir, "best.pt")
    log_path = os.path.join(args.out_dir, "train_log.csv")
    start_epoch, best_f1, stale = 1, -1.0, 0

    if ck is not None:
        model.load_state_dict(ck["model"], strict=not hasattr(model, "trainable_state_dict"))
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema") is not None:
            ema.module.load_state_dict(ck["ema"], strict=not hasattr(model, "trainable_state_dict"))
        start_epoch, best_f1, stale = ck["epoch"] + 1, ck["best_f1"], ck["stale"]
        print(f"Resumed at epoch {start_epoch} (best val macro-F1 so far {best_f1:.4f})")
    elif args.resume:
        print("No last.pt found; starting fresh.")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, running, seen, correct, counted, n_bad = time.time(), 0.0, 0, 0, 0, 0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            x, m, y = (batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True),
                       batch[2].to(device, non_blocking=True))
            mk = batch[3].to(device, non_blocking=True) if len(batch) > 3 else None
            optimizer.zero_grad(set_to_none=True)
            mixed = args.mix_prob > 0 and np.random.rand() < args.mix_prob
            if mixed:
                mixed_out = mix_batch(x, y, m, mode=args.mix_mode, mask=mk)
                x, m, ya, yb, lam = mixed_out[:5]
                if mk is not None:
                    mk = mixed_out[5]
            with torch.autocast(device.type, enabled=amp):
                out = model(x, m)
                loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb) if mixed else criterion(out, y)
                if mk is not None and getattr(model, "last_aux", None) is not None:
                    aux = model.last_aux.float()                        # (B, h, w) patch logits
                    tgt = nn.functional.adaptive_avg_pool2d(mk.float(), aux.shape[-2:]).squeeze(1)
                    ok = tgt.flatten(1).min(1).values >= 0     # photos (or MixUp pairs) without a usable mask drop out
                    if ok.any():
                        aux_loss = nn.functional.binary_cross_entropy_with_logits(aux[ok], tgt[ok])
                        loss = loss + args.lesion_aux * aux_loss
            if not torch.isfinite(loss):
                n_bad += 1                                  # non-finite loss: skip this batch, never step on it
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            gstep = locals().get("gstep", (epoch - 1) * len(train_loader)) + 1
            if hasattr(model, "after_step"):
                model.after_step(gstep)
            if ema is not None:
                ema.update(model)
            running += loss.item() * x.size(0)
            seen += x.size(0)
            if not mixed:   # training accuracy on the augmented batches (mixed batches have no single label)
                correct += (out.detach().argmax(1) == y).sum().item()
                counted += x.size(0)

        eval_model = ema.module if ema is not None else model
        logits, labels = predict(eval_model, val_loader, device, amp)
        preds = logits.argmax(1).numpy()
        val_f1 = f1_score(labels.numpy(), preds, average="macro")
        val_acc = (preds == labels.numpy()).mean()
        val_loss = nn.functional.cross_entropy(logits, labels).item()
        print(f"Epoch {epoch:02d}/{args.epochs} ({time.time() - t0:.0f}s) | "
              f"train_loss={running / max(1, seen):.4f} | val_loss={val_loss:.4f} "
              f"val_acc={val_acc:.4f} val_macroF1={val_f1:.4f} | train_acc={correct / max(1, counted):.4f}"
              + (f" | skipped {n_bad} non-finite batches" if n_bad else ""))

        with open(log_path, "a") as f:
            if epoch == 1 and not args.resume:
                f.write("epoch,train_loss,val_loss,val_acc,val_macro_f1,train_acc\n")
            f.write(f"{epoch},{running / max(1, seen):.5f},{val_loss:.5f},{val_acc:.5f},{val_f1:.5f},{correct / max(1, counted):.5f}\n")

        score = val_acc if args.select == "acc" else val_f1
        if score > best_f1:
            best_f1, stale = score, 0
            torch.save({"model": small(eval_model), "classes": CLASSES, "img_size": args.img_size,
                        "epoch": epoch, "val_macro_f1": val_f1, "val_acc": float(val_acc), "select": args.select,
                        "recipe": "v4", "norm": [list(norm[0]), list(norm[1])],
                        "foundation": is_foundation(args.backbone), "adapter": args.adapter,
                        "lesion_aux": args.lesion_aux > 0, "color_constancy": args.color_constancy,
                        "lora_rank": args.lora_rank,
                        "backbone": args.backbone, "meta_cols": meta_cols, "model_name": name,
                        "train_args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))}},
                       best_path)
            print(f"  -> new best (val {args.select} {score:.4f}) saved to {best_path}")
        else:
            stale += 1

        torch.save({"model": small(model), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "ema": small(ema.module) if ema is not None else None,
                    "epoch": epoch, "epochs": args.epochs, "best_f1": best_f1, "stale": stale}, last_path)

        if stale >= args.patience:
            print(f"Early stop: no val {args.select} gain for {args.patience} epochs.")
            break

    with open(os.path.join(args.out_dir, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"\nTraining done. Best val {args.select}: {best_f1:.4f}")
    print("Next: python src/oral_cancer_agent/evaluate.py  (test set, calibration, figures)")


if __name__ == "__main__":
    main()
