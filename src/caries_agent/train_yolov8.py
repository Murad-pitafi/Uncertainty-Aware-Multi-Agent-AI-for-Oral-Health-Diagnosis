"""
Caries detection with YOLO, on the dataset authors' own split.

The Zenodo release's "Benchmarking Dataset" folder holds all 6,312 images split
5,050 train / 631 valid / 631 test. That is the split behind the paper's reported
YOLOv8s mAP@0.5 = 0.841 (Ahmed et al., Sci Data 2025, "default parameters"), so it is
the default here: our numbers are then directly comparable. Classes: D = decay on a
permanent tooth, d = decay on a primary tooth.

Two presets:
  --preset paper     yolov8s, 640 px, 100 epochs, Ultralytics defaults (reproduce 0.841)
  --preset improved  yolo11s, 1024 px, 150 epochs, cosine LR, auto batch (small lesions need pixels)
Any explicit flag (--model, --imgsz, --epochs, --batch) overrides the preset.

Evaluation runs on BOTH valid and test; test is the number to report.

Usage:
    python src/caries_agent/train_yolov8.py --data-root data/caries_raw --preset paper
    python src/caries_agent/train_yolov8.py --data-root data/caries_raw --preset improved
    python src/caries_agent/train_yolov8.py --data-root data/caries_raw --preset improved --resume
"""
import argparse
import os
import shutil
import sys

from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from caries_agent.coco_utils import load_benchmark, load_merged_coco  # noqa: E402
from common.results import save_result  # noqa: E402

PRESETS = {
    "paper": dict(model="yolov8s.pt", imgsz=640, epochs=100, batch=16, extra={}),
    # sized to finish in ~3.5 h on Kaggle T4 x2; raise --epochs on a bigger GPU
    "improved": dict(model="yolo11s.pt", imgsz=1024, epochs=100, batch=16,
                     extra=dict(cos_lr=True, patience=30, close_mosaic=10, mixup=0.1)),
}


def _link(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:  # Windows without Developer Mode
        try:
            os.link(os.path.abspath(src), dst)
        except OSError:
            shutil.copy2(src, dst)


def _true_size(path):
    """Image size as Ultralytics sees it (EXIF orientation applied)."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).size  # (w, h)


def write_split(records, out_dir, split, stats):
    os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)
    for i, (img_path, w, h, boxes, cats) in enumerate(records):
        base = f"{i:05d}_{os.path.basename(img_path)}"
        _link(img_path, os.path.join(out_dir, "images", split, base))
        tw, th = _true_size(img_path)
        # boxes are in the annotation's pixel frame; if the JSON size is missing or
        # disagrees with the real photo (the 2 "corrupt" labels in run 1), use the photo
        W, H = (w, h) if (w and h) else (tw, th)
        if any(x + bw > W * 1.01 or y + bh > H * 1.01 for x, y, bw, bh in boxes):
            W, H = tw, th
            stats["resized"] += 1
        lines = []
        for (x, y, bw, bh), c in zip(boxes, cats):
            x0, y0 = max(0.0, x / W), max(0.0, y / H)
            x1, y1 = min(1.0, (x + bw) / W), min(1.0, (y + bh) / H)
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                stats["dropped_boxes"] += 1
                continue
            lines.append(f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
        with open(os.path.join(out_dir, "labels", split, os.path.splitext(base)[0] + ".txt"), "w") as f:
            f.write("\n".join(lines))


def build_benchmark_yolo(data_root, out_dir):
    yaml_path = os.path.join(out_dir, "data.yaml")
    if os.path.exists(yaml_path):
        print(f"Reusing YOLO dataset at {out_dir}")
        return yaml_path
    stats = {"resized": 0, "dropped_boxes": 0}
    names = None
    for split, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        records, cats = load_benchmark(data_root, folder)
        names = [cats[i] for i in sorted(cats)]
        write_split(records, out_dir, split, stats)
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(out_dir)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write(f"nc: {len(names)}\nnames: {names}\n")
    print(f"Built YOLO dataset from the official split -> {out_dir} | classes {names} | "
          f"{stats['resized']} images re-normalised to the real photo size, "
          f"{stats['dropped_boxes']} empty boxes dropped")
    return yaml_path


def build_own_split_yolo(data_root, out_dir, val_fraction=0.15, seed=42):
    """Old behaviour (run 1): random split of the 'Dataset' folder. Kept for comparison only."""
    import numpy as np
    yaml_path = os.path.join(out_dir, "data.yaml")
    if os.path.exists(yaml_path):
        return yaml_path
    records, cats = load_merged_coco(data_root)
    ids = sorted(cats)
    remap = {c: i for i, c in enumerate(ids)}
    records = sorted([(p, w, h, b, [remap[c] for c in cs]) for p, w, h, b, cs in records])
    order = np.random.RandomState(seed).permutation(len(records))
    val_idx = set(order[:int(len(records) * val_fraction)].tolist())
    stats = {"resized": 0, "dropped_boxes": 0}
    write_split([r for i, r in enumerate(records) if i not in val_idx], out_dir, "train", stats)
    write_split([r for i, r in enumerate(records) if i in val_idx], out_dir, "val", stats)
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(out_dir)}\ntrain: images/train\nval: images/val\n")
        f.write(f"nc: {len(ids)}\nnames: {[cats[i] for i in ids]}\n")
    return yaml_path


def record(metrics, split, model_name, args, note):
    p, r = float(metrics.box.mp), float(metrics.box.mr)
    names = metrics.names if hasattr(metrics, "names") else {}
    per_class = {}
    try:
        for i, c in enumerate(metrics.box.ap_class_index):
            per_class[names.get(int(c), str(c))] = {
                "precision": float(metrics.box.p[i]), "recall": float(metrics.box.r[i]),
                "map50": float(metrics.box.ap50[i]), "map50_95": float(metrics.box.ap[i])}
    except Exception:
        pass
    save_result("caries", model_name,
                metrics={"precision": p, "recall": r, "f1": 2 * p * r / (p + r + 1e-9),
                         "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)},
                args=args, extra={"per_class": per_class}, eval_split=split, notes=note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--preset", choices=list(PRESETS), default="paper")
    ap.add_argument("--split-source", choices=["benchmark", "own"], default="benchmark",
                    help="benchmark = authors' 5,050/631/631 split (default); own = run-1 behaviour")
    ap.add_argument("--data-yaml", default=None, help="Use an existing data.yaml instead")
    ap.add_argument("--model", default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4, help="Use 2 on Windows laptops")
    ap.add_argument("--device", default=None, help='GPU(s), e.g. 0 or "0,1" for both Kaggle T4s')
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true",
                    help="Skip training; evaluate the best.pt already saved (e.g. after a timeout)")
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    for k in ("model", "imgsz", "epochs", "batch"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    model_name = os.path.splitext(os.path.basename(cfg["model"]))[0] + f"_{cfg['imgsz']}"
    run_name = f"{args.preset}_{model_name}"
    project = os.path.abspath(os.path.join("checkpoints", "yolo_caries"))
    print(f"Preset '{args.preset}': {cfg}")

    from ultralytics import YOLO

    last_ckpt = os.path.join(project, run_name, "weights", "last.pt")
    if args.eval_only:
        if args.split_source == "benchmark" and not args.data_yaml:
            build_benchmark_yolo(args.data_root, "data/caries_yolo_benchmark_v2")  # val/test data for evaluation
        print("Evaluation only: using the saved best.pt")
    elif args.resume and os.path.exists(last_ckpt):
        print(f"Resuming from {last_ckpt}")
        model = YOLO(last_ckpt)
        model.train(resume=True)
    else:
        if args.resume:
            print(f"No checkpoint at {last_ckpt}; starting fresh.")
        if args.data_yaml:
            data_yaml = args.data_yaml
        elif args.split_source == "benchmark":
            data_yaml = build_benchmark_yolo(args.data_root, "data/caries_yolo_benchmark_v2")
        else:
            data_yaml = build_own_split_yolo(args.data_root, "data/caries_yolo")
        model = YOLO(cfg["model"])
        model.train(data=data_yaml, epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"],
                    workers=args.workers, project=project, name=run_name, exist_ok=True,
                    seed=42, deterministic=False, **({"device": args.device} if args.device else {}),
                    **cfg["extra"])

    best = YOLO(os.path.join(project, run_name, "weights", "best.pt"))
    note = f"preset={args.preset}, split={args.split_source}"
    print("\n=== Validation split ===")
    val = best.val(split="val", imgsz=cfg["imgsz"], batch=cfg["batch"], workers=args.workers)
    record(val, "val", model_name, args, note)
    if args.split_source == "benchmark" and not args.data_yaml:
        print("\n=== TEST split (report this one) ===")
        test = best.val(split="test", imgsz=cfg["imgsz"], batch=cfg["batch"], workers=args.workers)
        record(test, "test", model_name, args, note)
        print(f"\nTEST mAP50: {test.box.map50:.4f} | mAP50-95: {test.box.map:.4f}")
    print("Paper reference (YOLOv8s, default settings): mAP50 = 0.841")
    if args.split_source == "benchmark" and not args.data_yaml:
        import subprocess
        import sys
        gallery = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               "tools", "caries_gallery.py")
        subprocess.run([sys.executable, gallery, "--weights", os.path.join(project, run_name, "weights", "best.pt"),
                        "--imgsz", str(cfg["imgsz"])], check=False)  # figure only; never fails the run


if __name__ == "__main__":
    main()
