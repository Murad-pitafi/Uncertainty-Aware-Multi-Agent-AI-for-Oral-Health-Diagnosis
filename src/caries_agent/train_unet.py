"""
Trains U-Net on the caries dataset using bbox-derived pseudo-masks.

Matches the proposal's stated hyperparameters (Section 11.3):
  - 15 epochs, Adam optimizer, learning rate 1e-4

Usage:
    python src/caries_agent/train_unet.py --data-root data/caries_raw --epochs 15 --batch-size 8
"""
import argparse
import os
import sys
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from caries_agent.dataset import CariesSegmentationDataset
from caries_agent.coco_utils import load_benchmark, load_merged_coco
from caries_agent.model import UNet


def dice_coefficient(pred, target, eps=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * intersection + eps) / (union + eps)).mean().item()


def iou_score(pred, target, eps=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = ((pred + target) > 0).float().sum(dim=(1, 2, 3))
    return ((intersection + eps) / (union + eps)).mean().item()


def pixel_accuracy(pred, target):
    pred = (torch.sigmoid(pred) > 0.5).float()
    correct = (pred == target).float().mean().item()
    return correct


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, total_iou, total_acc, n = 0.0, 0.0, 0.0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for imgs, masks in tqdm(loader, desc="train" if train else "val", leave=False):
            imgs, masks = imgs.to(device), masks.to(device)

            if train:
                optimizer.zero_grad()

            preds = model(imgs)
            loss = criterion(preds, masks)

            if train:
                loss.backward()
                optimizer.step()

            bs = imgs.size(0)
            total_loss += loss.item() * bs
            total_iou += iou_score(preds, masks) * bs
            total_acc += pixel_accuracy(preds, masks) * bs
            n += bs

    return total_loss / n, total_iou / n, total_acc / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--out", default="checkpoints/unet_caries.pt")
    ap.add_argument("--resume", action="store_true",
                     help="Resume from checkpoints/unet_caries_last.pt if it exists — "
                          "use this after any interruption instead of restarting from epoch 1")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--split-source", choices=["benchmark", "own"], default="benchmark",
                    help="benchmark = authors' train/valid/test split (default); own = run-1 random split")
    ap.add_argument("--ann-file", default=None, help="Explicit COCO JSON (skips auto-detection)")
    ap.add_argument("--include-benchmark", action="store_true",
                    help="Also merge the Benchmarking Dataset annotations (off by default)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cpu":
        print("WARNING: no GPU detected. Training will be very slow — "
              "consider running on Kaggle/Colab or the campus GPU instead.")

    if args.split_source == "benchmark":
        tr_rec, _ = load_benchmark(args.data_root, "train")
        va_rec, _ = load_benchmark(args.data_root, "valid")
        train_ds = CariesSegmentationDataset(None, img_size=args.img_size, records=tr_rec, presplit=True)
        val_ds = CariesSegmentationDataset(None, img_size=args.img_size, records=va_rec, presplit=True)
    else:
        records, _ = load_merged_coco(args.data_root, ann_file=args.ann_file,
                                      include_benchmark=args.include_benchmark)
        train_ds = CariesSegmentationDataset(args.data_root, img_size=args.img_size, split="train", records=records)
        val_ds = CariesSegmentationDataset(args.data_root, img_size=args.img_size, split="val", records=records)
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = UNet(in_channels=3, out_channels=1).to(device)
    bce = torch.nn.BCEWithLogitsLoss()

    def criterion(logits, target):
        # BCE + soft Dice: most pixels are background, Dice keeps the lesions from being ignored
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(1, 2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1)
        return bce(logits, target) + dice.mean()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    last_ckpt_path = args.out.replace(".pt", "_last.pt")
    best_val_iou = 0.0
    start_epoch = 1

    if args.resume and os.path.exists(last_ckpt_path):
        checkpoint = torch.load(last_ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_iou = checkpoint["best_val_iou"]
        print(f"Resumed from {last_ckpt_path} — continuing from epoch {start_epoch}, "
              f"best_val_iou so far = {best_val_iou:.4f}")
    elif args.resume:
        print(f"--resume was set but no checkpoint found at {last_ckpt_path} — starting fresh.")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, train_iou, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_iou, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        dt = time.time() - t0

        print(f"Epoch {epoch:02d}/{args.epochs} ({dt:.0f}s) | "
              f"train_loss={train_loss:.4f} train_iou={train_iou:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_iou={val_iou:.4f} val_acc={val_acc:.4f}")

        # Save a resumable checkpoint EVERY epoch, not just on improvement — this is
        # what protects you against a mid-training interruption (power/internet/session timeout).
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_iou": max(best_val_iou, val_iou),
        }, last_ckpt_path)

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), args.out)
            print(f"  -> saved new best checkpoint (val_iou={val_iou:.4f}) to {args.out}")

    print(f"\nDone. Best val IoU: {best_val_iou:.4f}. Best checkpoint: {args.out}")
    print(f"Resumable checkpoint (every epoch): {last_ckpt_path}")
    print("Target from proposal: IoU > 0.85, accuracy > 97%. Compare against these numbers directly.")


if __name__ == "__main__":
    main()
