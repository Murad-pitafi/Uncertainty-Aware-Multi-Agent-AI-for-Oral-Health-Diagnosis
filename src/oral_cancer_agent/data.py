"""
Data handling for the oral cancer agent (Piyarathne et al. 2024, 3,000 images / 714 patients).

What this module does:
  - reads Imagewise_Data.csv and works out which columns hold the image name, the
    patient ID and the diagnosis, by looking at the values rather than trusting the
    headers (override with --image-col / --patient-col / --label-col if needed)
  - maps diagnosis text onto the four study classes: Healthy, Benign, OPMD, OCA
  - splits by PATIENT, stratified by class, so no patient appears in both training
    and test. Several images per patient means an image-level split would leak.
  - optionally crops each photo to the annotated oral-cavity box, pads it square and
    caches it at 512 px, so training reads small files instead of 2 MB phone photos
"""
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ["Healthy", "Benign", "OPMD", "OCA"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def normalise_label(value):
    """Map free-text diagnosis to one of CLASSES, or None if it can't be placed."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    v = str(value).strip().lower()
    # order matters: "potentially malignant" must be caught before "malignant"
    if "opmd" in v or "potentially" in v or any(k in v for k in (
            "leukoplakia", "erythroplakia", "submucous", "osmf", "lichen")):
        return "OPMD"
    if v in ("oca", "oc", "oscc") or any(k in v for k in ("cancer", "carcinoma", "malignan")):
        return "OCA"
    if "benign" in v:
        return "Benign"
    if any(k in v for k in ("healthy", "normal")):
        return "Healthy"
    return None


def index_images(root):
    idx = {}
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.lower().endswith(IMAGE_EXTS):
                full = os.path.join(dirpath, fn)
                idx.setdefault(fn.lower(), full)
                idx.setdefault(os.path.splitext(fn)[0].lower(), full)
    return idx


def _match_rate(series, idx):
    vals = series.dropna().astype(str).head(300)
    if vals.empty:
        return 0.0
    hits = sum(os.path.basename(v).strip().lower() in idx for v in vals)
    return hits / len(vals)


def detect_columns(df, img_index, image_col=None, patient_col=None, label_col=None):
    cols = list(df.columns)
    if image_col is None:
        scored = sorted(((c, _match_rate(df[c], img_index)) for c in cols), key=lambda t: -t[1])
        if scored and scored[0][1] > 0.5:
            image_col = scored[0][0]
    if label_col is None:
        best, best_rate = None, 0.0
        for c in cols:
            if c == image_col:
                continue
            vals = df[c].dropna()
            if vals.empty:
                continue
            mapped = vals.map(normalise_label)
            rate = mapped.notna().mean()
            if rate > best_rate and mapped.nunique() >= 2:
                best, best_rate = c, rate
        if best_rate > 0.8:
            label_col = best
    if patient_col is None:
        patient_col = detect_patient_column(df, None, exclude=(image_col, label_col))
    return image_col, patient_col, label_col


def detect_patient_column(df, patientwise=None, exclude=()):
    """
    Find the per-image column that identifies the patient.

    A real patient ID repeats across a patient's images (fewer unique values than rows)
    and, when Patientwise_Data.csv is available, its values are the key of that table.
    Matching values against the per-patient table, not guessing from the header, is
    what makes this safe: "Age" can look like an ID by name or by range, but it never
    covers most of the patient keys.
    """
    n = len(df)
    keys = []
    if patientwise is not None:
        for pc in patientwise.columns:
            col = patientwise[pc].dropna().astype(str).str.strip()
            if len(col) and col.nunique() == len(col):
                keys.append(set(col))
    best, best_score = None, 0.0
    for c in df.columns:
        if c in exclude:
            continue
        vals = df[c].dropna().astype(str).str.strip()
        u = vals.nunique()
        if u < 20 or u > 0.8 * n or vals.empty:
            continue  # constants, small categories and per-image ids are not patient ids
        named = bool(re.search(r"patient|subject|case|\bpt|\bid\b|_id|id_|code|mrn|reg", str(c), re.I))
        if re.search(r"age|year|score|date|time|size|count", str(c), re.I) and not re.search(r"id", str(c), re.I):
            continue
        score = 0.5 if named else 0.0
        for k in keys:
            inside = vals.isin(k).mean()          # image rows that point at a known patient
            covers = len(set(vals) & k) / len(k)  # share of patients seen in the image table
            if inside > 0.95 and covers > 0.8:
                score = max(score, 1.0 + inside)
        if score > best_score:
            best, best_score = c, score
    if keys:
        return best if best_score >= 1.0 else None
    return best if best_score >= 0.5 else None


def patient_from_filenames(names):
    """Fallback: a patient code at the start of the file name, e.g. 'P0123_2.jpg' or '123-04.jpg'."""
    stems = pd.Series([os.path.splitext(os.path.basename(str(n)))[0] for n in names])
    for pattern in (r"^(.*)[_\- ][^_\- ]+$", r"^([A-Za-z]*\d+)"):
        g = stems.str.extract(pattern, expand=False)
        if g.notna().mean() > 0.95:
            u = g.nunique()
            if 0.1 * len(stems) < u < 0.7 * len(stems):
                return g
    return None


def canon_id(v):
    """'r_1', 'R-01', ' R-001 ' -> 'R-1': case, separators and zero padding don't matter."""
    s = re.sub(r"[\s_]+", "-", str(v).strip().upper())
    return re.sub(r"\d+", lambda m: str(int(m.group())), s)


def patientwise_key_column(pw):
    """The Patientwise column that is a unique key (prefers a header naming the patient)."""
    if pw is None:
        return None
    cands = [c for c in pw.columns if pw[c].notna().all() and pw[c].astype(str).nunique() == len(pw)
             and not pd.api.types.is_float_dtype(pw[c])]
    named = [c for c in cands if re.search(r"patient|subject|\bid\b|_id|id$", str(c), re.I)]
    return (named or cands or [None])[0]


def patient_from_image_names(image_names, patient_keys):
    """
    Patient of each image from its name, checked against the real patient list:
    'R-01-01' -> try 'R-01-01', 'R-01', 'R' and keep the longest prefix that is a key
    of Patientwise_Data.csv. Returns (canonical patient key or None) per name.
    """
    keys = {canon_id(k): str(k).strip() for k in patient_keys}
    out = []
    for n in image_names:
        stem = canon_id(os.path.splitext(os.path.basename(str(n)))[0])
        parts = [x for x in stem.split("-") if x]
        hit = None
        for j in range(len(parts), 0, -1):
            cand = "-".join(parts[:j])
            if cand in keys:
                hit = keys[cand]
                break
        out.append(hit)
    return pd.Series(out, dtype=object)


def refresh_patient_ids(table, raw_dir, patient_col=None, image_col=None, allow_image_split=False, verbose=True):
    """
    Set table['patient_id'] from the dataset's own CSVs, keyed by image file name, so it
    works on a prepared cache without the raw photos. Refuses an image-level split
    (one 'patient' per image) unless allow_image_split is set.

    Order of preference:
      1. --patient-col, if given
      2. image name matched against the Patientwise_Data.csv keys ('R-01-01' -> 'R-01')
      3. a column of Imagewise_Data.csv whose values are the Patientwise keys
      4. a file-name prefix (last resort; only if Patientwise_Data.csv is missing)
    """
    iw_path = os.path.join(raw_dir, "Imagewise_Data.csv")
    pw_path = os.path.join(raw_dir, "Patientwise_Data.csv")
    if not os.path.exists(iw_path):
        raise FileNotFoundError(f"{iw_path} is needed to recover patient IDs.")
    iw = pd.read_csv(iw_path)
    pw = pd.read_csv(pw_path) if os.path.exists(pw_path) else None

    keys = {}
    for i, rp in enumerate(table["rel_path"]):
        b = os.path.basename(str(rp)).lower()
        keys[b] = i
        keys[os.path.splitext(b)[0]] = i
    if image_col is None:
        scored = sorted(((c, _match_rate(iw[c], keys)) for c in iw.columns), key=lambda t: -t[1])
        image_col = scored[0][0] if scored and scored[0][1] > 0.5 else None
    if image_col is None:
        raise RuntimeError(f"No column of Imagewise_Data.csv matches the image file names. Columns: {list(iw.columns)}")

    pids, source = None, None
    pw_key = patientwise_key_column(pw)
    if patient_col is None and pw_key is not None:
        # map every cached image to its Imagewise row, then derive the patient from that row's name
        row_pid = patient_from_image_names(iw[image_col], pw[pw_key])
        name_to_pid = {}
        for a, b in zip(iw[image_col], row_pid):
            base = os.path.basename(str(a)).strip().lower()
            name_to_pid[base] = b
            name_to_pid[os.path.splitext(base)[0]] = b

        def lookup_name(rp):
            b = os.path.basename(str(rp)).lower()
            hit = name_to_pid.get(b, name_to_pid.get(os.path.splitext(b)[0]))
            if hit is None:  # cache files are '<hash>_<original stem>.jpg'
                stem = os.path.splitext(b)[0]
                stem = stem.split("_", 1)[1] if re.match(r"^[0-9a-f]{10}_", stem) else stem
                hit = name_to_pid.get(stem)
            return hit
        cand = table["rel_path"].map(lookup_name)
        if cand.notna().mean() > 0.95:
            pids, source = cand, f"image name matched to Patientwise {pw_key!r}"
            if verbose:
                miss = table.loc[cand.isna(), "rel_path"].head(5).tolist()
                if miss:
                    print(f"  {int(cand.isna().sum())} images without a patient match, e.g. {miss}")
                if "Image Count" in pw.columns:
                    want = dict(zip(pw[pw_key].astype(str).str.strip(), pw["Image Count"]))
                    got = cand.value_counts()
                    agree = np.mean([got.get(k, 0) == v for k, v in want.items()])
                    print(f"  Images per patient agree with Patientwise 'Image Count' for {agree:.1%} of patients")
        elif verbose:
            print(f"Image names matched Patientwise keys for only {cand.notna().mean():.1%} of images; "
                  "trying other methods.")

    if pids is None and patient_col is None:
        patient_col = detect_patient_column(iw, pw, exclude=(image_col,))

    if pids is not None:
        pass
    elif patient_col is not None:
        name_to_pid = {os.path.basename(str(a)).strip().lower(): str(b).strip()
                       for a, b in zip(iw[image_col], iw[patient_col])}
        name_to_pid.update({os.path.splitext(k)[0]: v for k, v in list(name_to_pid.items())})
        def lookup(rp):
            b = os.path.basename(str(rp)).lower()
            return name_to_pid.get(b, name_to_pid.get(os.path.splitext(b)[0]))
        pids = table["rel_path"].map(lookup)
        source = f"column {patient_col!r}"
    elif pw_key is None:
        pids = patient_from_filenames(table["rel_path"])
        source = "file-name prefix"
        if pids is None:
            pids = pd.Series([None] * len(table))
    else:
        # Patientwise exists but nothing matches it: a guessed prefix could split or merge
        # patients (the 850-group bug), so refuse rather than guess
        pids = pd.Series([None] * len(table))

    table = table.copy()
    ok = pids.notna().mean() > 0.95
    n_pat = pids.nunique() if ok else len(table)
    if ok and n_pat < 0.8 * len(table):
        table["patient_id"] = pids.fillna(table["rel_path"]).astype(str).values
        if verbose:
            per = table.groupby("patient_id").size()
            print(f"Patient IDs from {source}: {n_pat} patients, {len(table)} images "
                  f"(median {per.median():.0f}, max {per.max()} images per patient)")
        return table
    msg = (f"Could not recover patient IDs (Imagewise columns: {list(iw.columns)}; "
           f"Patientwise columns: {list(pw.columns) if pw is not None else 'missing'}). "
           "Pass --patient-col <name>. Splitting by image would leak patients between train and test.")
    if not allow_image_split:
        raise RuntimeError(msg)
    print("WARNING: " + msg + " Continuing with an IMAGE-level split because --allow-image-split was set.")
    table["patient_id"] = table["rel_path"].astype(str)
    return table


# Per-patient inputs allowed into the model. Deliberately an allow-list:
# 'Clinical Diagnosis' and 'Lesion Annotation Count' (Imagewise) describe the lesion and
# give the label away; 'Image Count' (Patientwise) is a by-product of how many lesions
# were photographed. None of these may ever be a model input.
META_COLS = ["age", "male", "smoking", "betel_quid", "alcohol"]
FORBIDDEN_INPUTS = ("Clinical Diagnosis", "Lesion Annotation Count", "Image Count", "Category")


def _find_col(df, *patterns):
    for c in df.columns:
        if any(re.search(p, str(c), re.I) for p in patterns):
            return c
    return None


def _yes_no(series):
    v = series.astype(str).str.strip().str.lower()
    return v.map(lambda s: 1.0 if s in ("yes", "y", "1", "true") else 0.0 if s in ("no", "n", "0", "false") else np.nan)


def load_patient_metadata(raw_dir):
    """
    Patientwise_Data.csv -> DataFrame indexed by canonical patient ID with META_COLS:
      age        years / 100 (missing -> median)
      male       1 = M, 0 = F (missing -> 0.5)
      smoking, betel_quid, alcohol   1 = Yes, 0 = No (missing -> 0)
    Imputation uses no labels, so it is the same in every fold.
    """
    pw_path = os.path.join(raw_dir, "Patientwise_Data.csv")
    if not os.path.exists(pw_path):
        raise FileNotFoundError(f"{pw_path} is needed for metadata fusion.")
    pw = pd.read_csv(pw_path)
    key = patientwise_key_column(pw)
    cols = {"age": _find_col(pw, r"^age"), "male": _find_col(pw, r"gender|sex"),
            "smoking": _find_col(pw, r"smok"), "betel_quid": _find_col(pw, r"betel|quid|areca"),
            "alcohol": _find_col(pw, r"alcohol")}
    missing = [k for k, c in cols.items() if c is None]
    if key is None or missing:
        raise RuntimeError(f"Patientwise_Data.csv: cannot find {missing or 'the patient key'}; columns {list(pw.columns)}")
    assert not any(c in FORBIDDEN_INPUTS for c in cols.values())
    age = pd.to_numeric(pw[cols["age"]], errors="coerce")
    sex = pw[cols["male"]].astype(str).str.strip().str.upper().str[:1].map({"M": 1.0, "F": 0.0})
    meta = pd.DataFrame({
        "age": age.fillna(age.median()) / 100.0,
        "male": sex.fillna(0.5),
        "smoking": _yes_no(pw[cols["smoking"]]).fillna(0.0),
        "betel_quid": _yes_no(pw[cols["betel_quid"]]).fillna(0.0),
        "alcohol": _yes_no(pw[cols["alcohol"]]).fillna(0.0),
    })
    meta.index = pw[key].map(canon_id)
    return meta[META_COLS].astype("float32")


def attach_metadata(table, raw_dir, verbose=True):
    """Add META_COLS to the image table by patient. Fails if many patients have no row."""
    meta = load_patient_metadata(raw_dir)
    keyed = table["patient_id"].map(canon_id)
    hit = keyed.isin(meta.index)
    if hit.mean() < 0.95:
        raise RuntimeError(f"Metadata found for only {hit.mean():.1%} of images; patient IDs and "
                           "Patientwise_Data.csv do not line up.")
    table = table.drop(columns=[c for c in META_COLS if c in table]).copy()
    vals = meta.reindex(keyed.values)
    vals = vals.fillna(meta.median())
    for c in META_COLS:
        table[c] = vals[c].values
    if verbose:
        print(f"Metadata attached for {hit.mean():.1%} of images: {META_COLS}")
    return table


def load_table(raw_dir, image_col=None, patient_col=None, label_col=None, verbose=True):
    """Returns a DataFrame with columns: image_path, patient_id, label, label_idx."""
    csv_path = os.path.join(raw_dir, "Imagewise_Data.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found. Run data/download_oral_cancer_dataset.py first.")
    df = pd.read_csv(csv_path)
    img_index = index_images(raw_dir)
    if not img_index:
        raise FileNotFoundError(f"No images found under {raw_dir}. Was Images.zip extracted?")

    image_col, patient_col, label_col = detect_columns(df, img_index, image_col, patient_col, label_col)
    if verbose:
        print(f"Imagewise_Data.csv: {len(df)} rows | columns: {list(df.columns)}")
        print(f"Detected -> image: {image_col!r} | patient: {patient_col!r} | label: {label_col!r}")
    if image_col is None or label_col is None:
        raise RuntimeError(
            "Could not detect the image-name or diagnosis column. Run "
            "`python src/oral_cancer_agent/inspect_dataset.py` and pass --image-col / --label-col.")

    out = pd.DataFrame({
        "image_path": df[image_col].astype(str).map(
            lambda v: img_index.get(os.path.basename(v).strip().lower())),
        "label": df[label_col].map(normalise_label),
        "raw_label": df[label_col].astype(str),
    })
    # placeholder; refresh_patient_ids() sets the real patient IDs from both CSVs
    out["patient_id"] = df[patient_col].astype(str) if patient_col is not None else out["image_path"]

    n0 = len(out)
    unmapped = out[out["label"].isna()]["raw_label"].value_counts()
    out = out.dropna(subset=["image_path", "label"]).drop_duplicates("image_path").reset_index(drop=True)
    out["label_idx"] = out["label"].map(CLASSES.index)
    # portable key, so a split made on Kaggle still matches on the campus GPU
    out["rel_path"] = out["image_path"].map(lambda p: os.path.relpath(p, raw_dir).replace("\\", "/"))
    if verbose:
        if len(out) < n0:
            print(f"Dropped {n0 - len(out)} rows (image not on disk, unmapped label, or duplicate).")
        if len(unmapped):
            print(f"Unmapped diagnosis values: {unmapped.to_dict()}")
        print("Class counts:", out["label"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict())
        print(f"Patients: {out['patient_id'].nunique()}")
    return out


def patient_split(table, test_frac=0.15, val_frac=0.15, seed=42):
    """Stratified, patient-grouped train/val/test split."""
    y, g = table["label_idx"].values, table["patient_id"].values
    n_test = max(2, round(1 / test_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    trval_idx, test_idx = next(sgkf.split(table, y, g))
    trval = table.iloc[trval_idx]
    n_val = max(2, round((1 - test_frac) / val_frac))
    sgkf2 = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed)
    tr_rel, val_rel = next(sgkf2.split(trval, trval["label_idx"].values, trval["patient_id"].values))

    split = np.empty(len(table), dtype=object)
    split[test_idx] = "test"
    split[trval_idx[tr_rel]] = "train"
    split[trval_idx[val_rel]] = "val"
    table = table.copy()
    table["split"] = split

    # hard guarantee: no patient crosses splits
    crossing = table.groupby("patient_id")["split"].nunique()
    assert (crossing == 1).all(), "patient leakage across splits"
    return table


def load_cavity_boxes(raw_dir):
    """filename(lower) -> [x, y, w, h] of the oral-cavity annotation, if present."""
    path = os.path.join(raw_dir, "Annotation.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        coco = json.load(f)
    cavity_ids = {c["id"] for c in coco.get("categories", [])
                  if "cavity" in str(c.get("name", "")).lower()}
    if not cavity_ids:
        return {}
    names = {im["id"]: os.path.basename(im["file_name"]).lower() for im in coco["images"]}
    boxes = {}
    for a in coco["annotations"]:
        if a["category_id"] in cavity_ids and a["image_id"] in names:
            key = names[a["image_id"]]
            x, y, w, h = a["bbox"]
            if key in boxes:  # union if several cavity polygons
                bx, by, bw, bh = boxes[key]
                x0, y0 = min(x, bx), min(y, by)
                x1, y1 = max(x + w, bx + bw), max(y + h, by + bh)
                x, y, w, h = x0, y0, x1 - x0, y1 - y0
            boxes[key] = [x, y, w, h]
    return boxes


def _cache_one(args):
    src, dst, box, size = args
    if os.path.exists(dst):
        return True
    img = cv2.imread(src)
    if img is None:
        return False
    if box is not None:
        H, W = img.shape[:2]
        x, y, w, h = box
        m = 0.08  # keep a small margin round the cavity
        x0, y0 = int(max(0, x - m * w)), int(max(0, y - m * h))
        x1, y1 = int(min(W, x + w * (1 + m))), int(min(H, y + h * (1 + m)))
        if x1 - x0 > 32 and y1 - y0 > 32:
            img = img[y0:y1, x0:x1]
    h, w = img.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side, 3), dtype=img.dtype)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = img
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    return cv2.imwrite(dst, canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])


def build_cache(table, raw_dir, cache_dir, size=512, crop_cavity=True, workers=8):
    boxes = load_cavity_boxes(raw_dir) if crop_cavity else {}
    if crop_cavity:
        print(f"Oral-cavity boxes available for {len(boxes)} images"
              + ("" if boxes else " (none found; using full photos)"))
    tag = f"{size}_{'crop' if boxes else 'full'}"
    root = os.path.join(cache_dir, tag)
    jobs, cached = [], []
    for p in table["image_path"]:
        # stable name: same source file -> same cache file, whatever the row order
        key = hashlib.md5(os.path.relpath(p, raw_dir).replace("\\", "/").encode()).hexdigest()[:10]
        dst = os.path.join(root, f"{key}_{os.path.splitext(os.path.basename(p))[0]}.jpg")
        jobs.append((p, dst, boxes.get(os.path.basename(p).lower()), size))
        cached.append(dst)
    with ThreadPoolExecutor(max(1, workers)) as ex:
        ok = list(ex.map(_cache_one, jobs))
    table = table.copy()
    table["cached_path"] = cached
    bad = (~np.array(ok)).sum()
    if bad:
        print(f"WARNING: {bad} images could not be read and were dropped.")
        table = table[np.array(ok)].reset_index(drop=True)
    # a self-contained index, so training can run from the cache alone
    # (e.g. a small private Kaggle dataset) without the 5.9 GB of raw photos
    portable = table.drop(columns=["image_path"]).copy()
    portable["cached_rel"] = [os.path.relpath(p, root).replace("\\", "/") for p in table["cached_path"]]
    portable.drop(columns=["cached_path"]).to_csv(os.path.join(root, "prepared.csv"), index=False)
    print(f"Cache ready: {root} ({len(table)} images, index in prepared.csv)")
    return table


def load_prepared(cache_dir, size=512, crop_cavity=True):
    """Load a cache built earlier. Returns None if there isn't a complete one."""
    tags = [f"{size}_crop", f"{size}_full"] if crop_cavity else [f"{size}_full"]
    for tag in tags:
        root = os.path.join(cache_dir, tag)
        idx = os.path.join(root, "prepared.csv")
        if os.path.exists(idx):
            t = pd.read_csv(idx, dtype={"patient_id": str})
            t["cached_path"] = [os.path.join(root, r) for r in t["cached_rel"]]
            if "split" in t and all(os.path.exists(p) for p in t["cached_path"]):
                print(f"Using prepared cache {root} ({len(t)} images); raw photos not needed.")
                return t
    return None



def patient_kfold_split(table, n_folds=5, fold=0, val_frac=0.15, seed=42):
    """
    Fold `fold` of a stratified, patient-grouped K-fold: that fold's patients are the test
    set; from the remaining patients a stratified, patient-grouped share is held out as
    validation (early stopping and temperature fitting); the rest is training. Every
    image is in the test set of exactly one fold.
    """
    y, g = table["label_idx"].values, table["patient_id"].values
    folds = list(StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(table, y, g))
    trval_idx, test_idx = folds[fold]
    trval = table.iloc[trval_idx]
    n_val = max(2, round(1 / val_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed + fold)
    tr_rel, val_rel = next(sgkf.split(trval, trval["label_idx"].values, trval["patient_id"].values))
    split = np.empty(len(table), dtype=object)
    split[test_idx] = "test"
    split[trval_idx[tr_rel]] = "train"
    split[trval_idx[val_rel]] = "val"
    table = table.copy()
    table["split"] = split
    assert (table.groupby("patient_id")["split"].nunique() == 1).all(), "patient leakage across splits"
    return table
