"""
Evaluates a trained U-Net checkpoint on the held-out validation split and
reports the metrics the proposal's evaluation table asks for
(Section 11.6): Accuracy, Precision, Recall, F1, IoU.

Usage:
    python src/caries_agent/evaluate.py --data-root data/caries_raw --checkpoint checkpoints/unet_caries.pt
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from caries_agent.dataset import CariesSegmentationDataset
from caries_agent.model import UNet
from caries_agent.coco_utils import load_benchmark
from common.results import save_result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--split-source", choices=["benchmark", "own"], default="benchmark")
    ap.add_argument("--split", default="test", help="benchmark split to score: test (report) or valid")
    ap.add_argument("--ann-file", default=None)
    ap.add_argument("--include-benchmark", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.split_source == "benchmark":
        rec, _ = load_benchmark(args.data_root, args.split)
        val_ds = CariesSegmentationDataset(None, img_size=args.img_size, records=rec, presplit=True)
        split_name = args.split
    else:
        val_ds = CariesSegmentationDataset(args.data_root, img_size=args.img_size, split="val",
                                           ann_file=args.ann_file, include_benchmark=args.include_benchmark)
        split_name = "val"
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = UNet().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    tp = fp = fn = tn = 0

    with torch.no_grad():
        for imgs, masks in tqdm(val_loader, desc="evaluating"):
            imgs, masks = imgs.to(device), masks.to(device)
            preds = (torch.sigmoid(model(imgs)) > 0.5).float()

            tp += ((preds == 1) & (masks == 1)).sum().item()
            fp += ((preds == 1) & (masks == 0)).sum().item()
            fn += ((preds == 0) & (masks == 1)).sum().item()
            tn += ((preds == 0) & (masks == 0)).sum().item()

    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-9)
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    iou = tp / (tp + fp + fn + 1e-9)

    print("\n=== Evaluation results (pixel-level, bbox-derived masks) ===")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"IoU:       {iou:.4f}")
    print("\nProposal targets: IoU > 0.85, Accuracy > 97%")
    save_result("caries", "unet",
                metrics={"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "iou": iou,
                         "n_images": len(val_ds)},
                args=args, eval_split=split_name, notes=f"pixel-level on bbox-derived masks, split={args.split_source}")


if __name__ == "__main__":
    main()
