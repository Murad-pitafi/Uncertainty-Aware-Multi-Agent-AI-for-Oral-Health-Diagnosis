"""
Lesion masks aligned with the image cache, from the dataset's COCO Annotation.json.

Used ONLY as an extra training target (--lesion-aux): the model learns to point at the lesion
while it learns the class. At test time the model gets the photo alone; no annotation is read.

Geometry matches data._cache_one exactly: crop to the oral-cavity box (+8% margin) ->
pad to a square (centred) -> resize to `size`. Masks are 8-bit PNGs (255 = lesion) named like
the cached JPEG, so a photo with no lesion polygon gets an all-zero mask.

    python -m oral_cancer_agent.lesion_masks --raw-dir data/oral_cancer_raw \
        --cache-dir data/oral_cancer_cache --out data/lesion_masks
"""
import argparse
import json
import os
from collections import Counter

import cv2
import numpy as np


def inspect(raw_dir):
    """Print the annotation categories and how many images carry each. Returns the COCO dict."""
    path = os.path.join(raw_dir, "Annotation.json")
    with open(path) as f:
        coco = json.load(f)
    cats = {c["id"]: c.get("name", str(c["id"])) for c in coco.get("categories", [])}
    per_cat = Counter(a["category_id"] for a in coco["annotations"])
    img_cat = Counter()
    seen = set()
    for a in coco["annotations"]:
        if (a["image_id"], a["category_id"]) not in seen:
            seen.add((a["image_id"], a["category_id"]))
            img_cat[a["category_id"]] += 1
    kinds = Counter(("polygon" if isinstance(a.get("segmentation"), list) and a["segmentation"]
                     else "rle" if isinstance(a.get("segmentation"), dict) else "bbox only")
                    for a in coco["annotations"])
    print(f"Annotation.json: {len(coco['images'])} images, {len(coco['annotations'])} annotations, shapes {dict(kinds)}")
    for cid, name in cats.items():
        print(f"  category {cid:>3} {name!r:32s} annotations {per_cat[cid]:5d}  images {img_cat[cid]:5d}")
    return coco


def _cavity_and_lesion_ids(coco):
    cavity, lesion = set(), set()
    for c in coco.get("categories", []):
        (cavity if "cavity" in str(c.get("name", "")).lower() else lesion).add(c["id"])
    return cavity, lesion


def _polys(seg):
    """COCO polygons as a list of flat [x1, y1, x2, y2, ...] lists. This dataset stores one flat list
    per annotation instead of a list of lists; both forms are accepted."""
    if isinstance(seg, list) and seg and isinstance(seg[0], (int, float)):
        return [seg]
    return seg


def _draw(mask, ann):
    seg = _polys(ann.get("segmentation"))
    if isinstance(seg, list) and seg:
        for poly in seg:
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    elif isinstance(seg, dict):   # RLE
        try:
            from pycocotools import mask as mu
            rle = mu.frPyObjects(seg, *mask.shape) if isinstance(seg.get("counts"), list) else seg
            mask[mu.decode(rle).astype(bool)] = 255
        except ImportError:
            x, y, w, h = map(int, ann["bbox"])
            mask[y:y + h, x:x + w] = 255
    elif "bbox" in ann:
        x, y, w, h = map(int, ann["bbox"])
        mask[y:y + h, x:x + w] = 255


def _content_ratio(cached_path, dark=6.0):
    """Width/height of the photo crop inside a cached square, read from its black padding bars."""
    g = cv2.imread(cached_path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    n = g.shape[0]

    def bars(prof):
        lead = 0
        while lead < n // 2 and prof[lead] < dark:
            lead += 1
        trail = 0
        while trail < n // 2 and prof[n - 1 - trail] < dark:
            trail += 1
        return lead + trail

    rows, cols = g.mean(axis=1), g.mean(axis=0)
    ch, cw = n - bars(rows), n - bars(cols)
    return cw / max(ch, 1)


def _crop_window(box, ratio):
    """Recover the crop window data._cache_one used (x0, y0, x1, y1 in original pixels) without the photo
    size (Annotation.json has none). Near edges clamp at 0 (known). A far edge may have clamped at the unknown
    photo border; the padding ratio of the cached square tells which. Returns None when it cannot be decided
    (both far edges clamped, or two different answers fit) -- that photo then gets no lesion target."""
    x, y, w, h = box
    m = 0.08
    x0, y0 = int(max(0, x - m * w)), int(max(0, y - m * h))
    x1u, y1u = int(x + w * (1 + m)), int(y + h * (1 + m))
    x1_min, y1_min = int(x + w), int(y + h)           # the cavity itself lies inside the photo
    if ratio is None:
        return None
    tol = 0.01 * max(x1u - x0, y1u - y0)
    if abs((x1u - x0) / max(1, y1u - y0) - ratio) * (y1u - y0) <= tol:
        return x0, y0, x1u, y1u                       # nothing clamped
    cands = []
    y1 = y0 + (x1u - x0) / ratio                      # width unclamped, height clamped
    if y1_min - tol <= y1 <= y1u - tol:
        cands.append((x0, y0, x1u, int(round(max(y1, y1_min)))))
    x1 = x0 + ratio * (y1u - y0)                      # height unclamped, width clamped
    if x1_min - tol <= x1 <= x1u - tol:
        cands.append((x0, y0, int(round(max(x1, x1_min))), y1u))
    return cands[0] if len(cands) == 1 else None


def _render_window(anns, window, size):
    """Lesion polygons drawn in crop-window coordinates, padded to a square and resized like the cache."""
    x0, y0, x1, y1 = window
    W, H = max(1, x1 - x0), max(1, y1 - y0)
    canvas_w = np.zeros((H, W), np.uint8)
    for a in anns:
        b = dict(a)
        if isinstance(a.get("segmentation"), list):
            b["segmentation"] = [[(v - x0) if k % 2 == 0 else (v - y0) for k, v in enumerate(poly)]
                                 for poly in _polys(a["segmentation"])]
        if "bbox" in a:
            bx, by, bw, bh = a["bbox"]
            b["bbox"] = [bx - x0, by - y0, bw, bh]
        _draw(canvas_w, b)
    side = max(H, W)
    canvas = np.zeros((side, side), dtype=np.uint8)
    canvas[(side - H) // 2:(side - H) // 2 + H, (side - W) // 2:(side - W) // 2 + W] = canvas_w
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def _cache_geometry(mask, box, size):
    """Same steps as data._cache_one, applied to a single-channel mask."""
    if box is not None:
        H, W = mask.shape[:2]
        x, y, w, h = box
        m = 0.08
        x0, y0 = int(max(0, x - m * w)), int(max(0, y - m * h))
        x1, y1 = int(min(W, x + w * (1 + m))), int(min(H, y + h * (1 + m)))
        if x1 - x0 > 32 and y1 - y0 > 32:
            mask = mask[y0:y1, x0:x1]
    h, w = mask.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.uint8)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = mask
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def mask_path(mask_dir, cached_path):
    return os.path.join(mask_dir, os.path.splitext(os.path.basename(cached_path))[0] + ".png")


def build(raw_dir, cache_dir, out_dir, size=512):
    from oral_cancer_agent.data import load_cavity_boxes, load_prepared
    coco = inspect(raw_dir)
    cavity, lesion = _cavity_and_lesion_ids(coco)
    if not lesion:
        raise SystemExit("No lesion categories in Annotation.json: --lesion-aux cannot be used.")
    table = load_prepared(cache_dir, size)
    if table is None:
        raise SystemExit(f"No prepared cache in {cache_dir}")
    boxes = load_cavity_boxes(raw_dir)
    stem = lambda p: os.path.splitext(os.path.basename(p))[0].lower()
    images = {stem(im["file_name"]): im for im in coco["images"]}
    anns = {}
    for a in coco["annotations"]:
        if a["category_id"] in lesion:
            anns.setdefault(a["image_id"], []).append(a)
    os.makedirs(out_dir, exist_ok=True)
    n_found, n_lesion, n_skip, cover = 0, 0, 0, {}
    for p, lab in zip(table["cached_path"], table["label"] if "label" in table else [""] * len(table)):
        orig = os.path.basename(p).split("_", 1)[1]          # cache name = <10-char key>_<original stem>.jpg
        im = images.get(stem(orig))
        if im is None:
            m = np.zeros((size, size), np.uint8)
        else:
            n_found += 1
            box = boxes.get(os.path.basename(im["file_name"]).lower())
            if "height" in im and "width" in im:      # exact path when the sizes are known
                full = np.zeros((int(im["height"]), int(im["width"])), np.uint8)
                for a in anns.get(im["id"], []):
                    _draw(full, a)
                m = _cache_geometry(full, box, size)
            else:                                     # this dataset: no sizes in Annotation.json
                win = _crop_window(box, _content_ratio(p)) if box is not None else None
                if win is None:
                    n_skip += 1                       # geometry undecidable: no mask file = no lesion target
                    continue
                m = _render_window(anns.get(im["id"], []), win, size)
        n_lesion += int(m.max() > 0)
        cover.setdefault(lab, []).append((m > 127).mean())
        cv2.imwrite(mask_path(out_dir, p), m)
    print(f"Masks: {len(table) - n_skip} written to {out_dir}; {n_found} matched an annotation entry; "
          f"{n_lesion} contain a lesion; {n_skip} skipped (crop geometry undecidable -> excluded from the lesion loss)")
    for lab, v in cover.items():
        v = np.asarray(v)
        print(f"  {lab or 'all':8s} images {len(v):5d} | with lesion {np.mean(v > 0):.0%} | "
              f"median lesion area {np.median(v[v > 0]) if (v > 0).any() else 0:.1%} of the crop")
    return n_lesion


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/oral_cancer_raw")
    ap.add_argument("--cache-dir", default="data/oral_cancer_cache")
    ap.add_argument("--out", default="data/lesion_masks")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--inspect-only", action="store_true")
    a = ap.parse_args()
    if a.inspect_only:
        inspect(a.raw_dir)
    else:
        build(a.raw_dir, a.cache_dir, a.out, a.size)
