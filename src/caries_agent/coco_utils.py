"""
Finds and merges the COCO annotation files in the extracted Zenodo caries release.

The release ships two archives: `Dataset.zip` (the full ~6,300-image set) and
`Benchmarking Dataset.zip` (a smaller subset). The first training run picked up a
benchmarking JSON by accident and trained on 232 images. This module fixes that:

- every JSON with COCO structure is found and its image count printed
- anything under a path containing "benchmark" is skipped by default
- the remaining files are merged, de-duplicated by image file name
- an explicit --ann-file always wins over auto-detection
"""
import glob
import json
import os


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP", ".Jpg")


def _is_coco(path):
    try:
        with open(path) as f:
            d = json.load(f)
        return isinstance(d, dict) and "images" in d and "annotations" in d, d
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return False, None


def list_coco_files(data_root):
    """Return [(path, n_images, n_annotations)] for every COCO JSON under data_root."""
    found = []
    for path in sorted(glob.glob(os.path.join(data_root, "**", "*.json"), recursive=True)):
        ok, d = _is_coco(path)
        if ok:
            found.append((path, len(d["images"]), len(d["annotations"])))
    return found


def build_image_index(data_root):
    """basename -> full path for every image under data_root (built once, not per image)."""
    index = {}
    for root, _, files in os.walk(data_root):
        for fn in files:
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                index.setdefault(fn, os.path.join(root, fn))
    return index


def load_merged_coco(data_root, ann_file=None, include_benchmark=False, verbose=True):
    """
    Returns (records, categories) where records = [(image_path, width, height, [bbox,...], [cat_id,...])].
    """
    if ann_file:
        chosen = [ann_file]
    else:
        all_files = list_coco_files(data_root)
        if not all_files:
            raise FileNotFoundError(
                f"No COCO-format JSON found under {data_root}. Pass --ann-file explicitly."
            )
        if verbose:
            print("COCO annotation files found:")
            for p, ni, na in all_files:
                print(f"  {ni:6d} images | {na:6d} boxes | {p}")
        chosen = [p for p, _, _ in all_files
                  if include_benchmark or "benchmark" not in p.lower()]
        if not chosen:
            # everything was benchmark-labelled; fall back to the single largest file
            chosen = [max(all_files, key=lambda t: t[1])[0]]

    index = build_image_index(data_root)
    records, seen, categories = [], set(), {}
    missing = 0

    for path in chosen:
        with open(path) as f:
            coco = json.load(f)
        for c in coco.get("categories", []):
            categories.setdefault(c["id"], c["name"])
        anns_by_img = {}
        for a in coco["annotations"]:
            anns_by_img.setdefault(a["image_id"], []).append(a)
        local_dir = os.path.dirname(path)
        for im in coco["images"]:
            base = os.path.basename(im["file_name"])
            if base in seen:
                continue
            direct = os.path.join(local_dir, im["file_name"])
            img_path = direct if os.path.exists(direct) else index.get(base)
            if img_path is None:
                missing += 1
                continue
            seen.add(base)
            anns = anns_by_img.get(im["id"], [])
            records.append((
                img_path, im.get("width"), im.get("height"),
                [a["bbox"] for a in anns],
                [a["category_id"] for a in anns],
            ))

    if verbose:
        print(f"Using {len(chosen)} annotation file(s) -> {len(records)} unique images"
              + (f" ({missing} referenced images not found on disk)" if missing else ""))
        print(f"Categories: {categories}")
    if not records:
        raise RuntimeError("Annotation files found, but none of their images exist on disk.")
    return records, categories


BENCH_SPLITS = ("train", "valid", "test")


def _name_keys(fn):
    """Loose keys for one file name: lower case, no extension, Roboflow '_jpg.rf.<hash>' removed."""
    import re
    b = os.path.basename(fn).lower()
    stem = os.path.splitext(b)[0]
    rf = re.sub(r"_(jpe?g|png|bmp)\.rf\.[0-9a-f]+$", "", stem)
    return [b, stem, rf]


def find_benchmark_root(data_root):
    """The 'Benchmarking Dataset' folder: the full 6,312 images with the authors' train/valid/test split."""
    for root, dirs, _ in os.walk(data_root):
        if "benchmark" in os.path.basename(root).lower() and all(s in dirs for s in BENCH_SPLITS):
            return root
    raise FileNotFoundError(
        f"No 'Benchmarking Dataset' folder with train/valid/test under {data_root}. "
        "Run: python data/download_caries_dataset.py --out data/caries_raw")


def _split_coco_files(bench_root, split):
    files = [p for p in glob.glob(os.path.join(bench_root, split, "coco", "**", "*.json"), recursive=True)
             if _is_coco(p)[0]]
    if not files:
        raise FileNotFoundError(f"No COCO JSON in {os.path.join(bench_root, split, 'coco')}")
    return files


def _labelme_labels(bench, split):
    """stem(lower) -> list of shape labels from the split's labelme folder (empty dict if none)."""
    out = {}
    for p in glob.glob(os.path.join(bench, split, "labelme", "**", "*.json"), recursive=True):
        try:
            d = json.load(open(p))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue
        key = os.path.splitext(os.path.basename(d.get("imagePath") or p))[0].lower()
        out[key] = [str(sh.get("label", "")) for sh in d.get("shapes", [])]
    return out


def load_benchmark(data_root, split, verbose=True, negatives=True):
    """
    Records for one split of the official benchmark ("train", "valid" or "test"),
    in the same format as load_merged_coco. Category ids are remapped by NAME to a
    fixed order shared by all three splits, so labels can never shift between splits.

    The COCO files list only images that contain caries (232 of the 628 test images).
    With negatives=True the remaining images of the split are added with no boxes, as
    caries-free background, which is how the authors' 5,050 / 631 / 631 split counts
    them. An unlisted image whose labelme file does carry a caries label is NOT added
    (it would be a missing annotation, not a negative) and is reported.
    """
    bench = find_benchmark_root(data_root)
    names = set()
    for s in BENCH_SPLITS:
        for p in _split_coco_files(bench, s):
            names.update(c["name"] for c in json.load(open(p)).get("categories", []))
    order = sorted(names)
    categories = {i: n for i, n in enumerate(order)}

    index = build_image_index(os.path.join(bench, split))
    loose = {}  # case-insensitive and Roboflow-suffix-insensitive fallbacks
    for fn, full in index.items():
        for k in _name_keys(fn):
            loose.setdefault(k, full)
    records, seen, missing, missing_examples = [], set(), 0, []
    for path in _split_coco_files(bench, split):
        coco = json.load(open(path))
        id2idx = {c["id"]: order.index(c["name"]) for c in coco.get("categories", [])}
        anns_by_img = {}
        for a in coco["annotations"]:
            if a["category_id"] in id2idx:
                anns_by_img.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            base = os.path.basename(im["file_name"])
            if base in seen:
                continue
            img_path = index.get(base) or next((loose[k] for k in _name_keys(base) if k in loose), None)
            if img_path is None:
                missing += 1
                if len(missing_examples) < 5:
                    missing_examples.append(base)
                continue
            seen.add(base)
            anns = anns_by_img.get(im["id"], [])
            records.append((img_path, im.get("width"), im.get("height"),
                            [a["bbox"] for a in anns], [id2idx[a["category_id"]] for a in anns]))
    n_pos, n_neg, conflicts = len(records), 0, []
    if negatives:
        lm = _labelme_labels(bench, split)
        caries_names = set(order)
        used = {r[0] for r in records}
        for full in sorted(set(index.values())):
            if full in used:
                continue
            labels = lm.get(os.path.splitext(os.path.basename(full))[0].lower(), [])
            if any(lab in caries_names for lab in labels):
                conflicts.append(os.path.basename(full))
                continue
            records.append((full, None, None, [], []))
            n_neg += 1
        if verbose:
            from collections import Counter
            tally = Counter(lab for labs in lm.values() for lab in labs)
            print(f"  labelme files in '{split}': {len(lm)} | shape labels {dict(tally.most_common(8))}")
            print(f"  '{split}': {n_pos} images with caries + {n_neg} caries-free images = {len(records)}"
                  + (f" | {len(conflicts)} unlisted images have caries in labelme and were left out, "
                     f"e.g. {conflicts[:3]}" if conflicts else ""))
    if verbose:
        n_listed = sum(len(json.load(open(p))["images"]) for p in _split_coco_files(bench, split))
        used = {r[0] for r in records[:n_pos]}
        unused = [f for f in set(index.values()) if f not in used]
        print(f"Benchmark split '{split}': {n_pos} annotated images | {n_listed} listed in "
              f"{len(_split_coco_files(bench, split))} JSON file(s) | {len(set(index.values()))} image files on disk"
              + (f" | {missing} listed but not found, e.g. {missing_examples}" if missing else "")
              + (f" | {len(unused)} on disk without COCO boxes, e.g. "
                 f"{[os.path.basename(u) for u in unused[:3]]}" if unused else "")
              + f" | classes {categories}")
    return records, categories
