"""
Caries prediction gallery: for test images, ground truth (green) next to the model's
detections (red, with confidence). Picks a mix: images with the most lesions, images with
missed lesions and images with false alarms, so the figure shows strengths and failures.

Usage:
    python tools/caries_gallery.py --weights checkpoints/yolo_caries/paper_yolov8s_640/weights/best.pt
    python tools/caries_gallery.py --weights <best.pt> --n 12 --conf 0.25 --imgsz 1024

Output: <weights dir>/../gallery/caries_gallery.png, one PNG per image, gallery_index.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def read_labels(path, w, h):
    boxes = []
    if os.path.exists(path):
        for line in open(path):
            p = line.split()
            if len(p) == 5:
                c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
                boxes.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/caries_yolo_benchmark_v2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=None, help="Defaults to the training size")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps
    from ultralytics import YOLO

    model = YOLO(args.weights)
    names = model.names
    ck = getattr(model, "ckpt", None) or {}
    imgsz = args.imgsz or int((ck.get("train_args") or {}).get("imgsz", 640))
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(args.weights)), "gallery")
    os.makedirs(out, exist_ok=True)

    imgs = sorted(p for p in glob.glob(os.path.join(args.data, "images", args.split, "*"))
                  if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    if not imgs:
        raise SystemExit(f"No images in {os.path.join(args.data, 'images', args.split)}")

    rows = []
    def one_by_one():  # a list source is batched all at once by some ultralytics versions (GPU out of memory)
        for path in imgs:
            yield model.predict(path, imgsz=imgsz, conf=args.conf, verbose=False, batch=1)[0]

    for r in one_by_one():
        h, w = r.orig_shape
        gt = read_labels(os.path.join(args.data, "labels", args.split,
                                      os.path.splitext(os.path.basename(r.path))[0] + ".txt"), w, h)
        pred = [(int(c), *b, float(s)) for c, b, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(),
                                                          r.boxes.conf.tolist())]
        matched_gt = sum(any(iou(g[1:], p[1:5]) >= 0.5 and g[0] == p[0] for p in pred) for g in gt)
        matched_pr = sum(any(iou(g[1:], p[1:5]) >= 0.5 and g[0] == p[0] for g in gt) for p in pred)
        rows.append({"path": r.path, "gt": gt, "pred": pred, "n_gt": len(gt), "missed": len(gt) - matched_gt,
                     "false_alarms": len(pred) - matched_pr})
    df = pd.DataFrame(rows)

    third = max(1, args.n // 3)
    pick = pd.concat([df[(df.missed == 0) & (df.false_alarms == 0)].sort_values("n_gt", ascending=False).head(third),
                      df[df.missed > 0].sort_values("missed", ascending=False).head(third),
                      df[df.false_alarms > 0].sort_values("false_alarms", ascending=False).head(third)])
    pick = pick[~pick.path.duplicated()]
    if len(pick) < args.n:
        pick = pd.concat([pick, df[~df.path.isin(pick.path)].sort_values("n_gt", ascending=False)
                          .head(args.n - len(pick))])
    pick = pick.assign(kind=np.where((pick.missed == 0) & (pick.false_alarms == 0), "all found",
                                     np.where(pick.missed > 0, "missed lesion(s)", "false alarm(s)")))

    def draw(ax, img, boxes, colour, with_conf):
        ax.imshow(img)
        for b in boxes:
            c, x0, y0, x1, y1 = b[:5]
            ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.4, ec=colour))
            label = names.get(c, str(c)) + (f" {b[5]:.2f}" if with_conf else "")
            ax.text(x0, y0 - 2, label, color="white", fontsize=6, bbox=dict(fc=colour, ec="none", pad=0.5))
        ax.axis("off")

    n = len(pick)
    fig, axes = plt.subplots(n, 2, figsize=(7, 3.2 * n), squeeze=False)
    for i, (_, row) in enumerate(pick.iterrows()):
        img = ImageOps.exif_transpose(Image.open(row.path)).convert("RGB")
        draw(axes[i, 0], img, row["gt"], "#1a7f37", False)
        draw(axes[i, 1], img, row["pred"], "#c62828", True)
        axes[i, 0].set_title(f"Ground truth ({row.n_gt})", fontsize=8)
        axes[i, 1].set_title(f"Predicted ({len(row['pred'])}): {row.kind}", fontsize=8)
        f2, a2 = plt.subplots(1, 2, figsize=(9, 4.5))
        draw(a2[0], img, row["gt"], "#1a7f37", False)
        draw(a2[1], img, row["pred"], "#c62828", True)
        a2[0].set_title("Ground truth", fontsize=9)
        a2[1].set_title(f"Predicted (conf ≥ {args.conf})", fontsize=9)
        f2.tight_layout()
        f2.savefig(os.path.join(out, f"{i:02d}_{os.path.splitext(os.path.basename(row.path))[0]}.png"), dpi=150)
        plt.close(f2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "caries_gallery.png"), dpi=150)
    pick[["path", "kind", "n_gt", "missed", "false_alarms"]].to_csv(os.path.join(out, "gallery_index.csv"), index=False)
    s = df[["n_gt", "missed", "false_alarms"]].sum()
    print(f"{len(df)} {args.split} images | lesions {s.n_gt} | missed {s.missed} | false alarms {s.false_alarms} "
          f"(IoU 0.5, conf {args.conf})")
    print(f"Gallery saved to {out}")


if __name__ == "__main__":
    main()
