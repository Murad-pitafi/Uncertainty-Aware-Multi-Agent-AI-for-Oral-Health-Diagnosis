"""
Downloads the open-access annotated intraoral caries dataset from Zenodo.

Source: Ahmed et al., "Annotated intraoral image dataset for dental caries
detection," Scientific Data 12:1297 (2025). Zenodo record 14827784.
No login or approval required.

- Resumes partial downloads (HTTP Range) and retries on timeouts, so a slow or
  dropping connection only costs the bytes since the last drop.
- Fetches "Benchmarking Dataset.zip" only: it holds all 6,312 images with the authors'
  train/valid/test split, which is what training and evaluation use. Add --include-full
  to also fetch "Dataset.zip" (same photos, organised by view, no split).

Usage:
    python data/download_caries_dataset.py --out data/caries_raw
"""
import argparse
import hashlib
import os
import sys
import time
import zipfile

import requests
from tqdm import tqdm

ZENODO_RECORD_ID = "14827784"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"


def get_file_list():
    resp = requests.get(ZENODO_API, timeout=60)
    resp.raise_for_status()
    files = resp.json().get("files", [])
    if not files:
        raise RuntimeError("No files returned by Zenodo; check https://zenodo.org/records/14827784")
    return files


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download_file(entry, out_dir, retries=30):
    key, url, size = entry["key"], entry["links"]["self"], entry.get("size", 0)
    checksum = entry.get("checksum", "")  # "md5:..."
    dest = os.path.join(out_dir, key)

    if os.path.exists(dest) and os.path.getsize(dest) == size:
        print(f"  [skip] {key} already downloaded")
        return dest

    for attempt in range(1, retries + 1):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if size and have >= size:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                start = have if mode == "ab" else 0
                with open(dest, mode) as f, tqdm(total=size or None, initial=start, unit="B",
                                                 unit_scale=True, desc=key) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            if not size or os.path.getsize(dest) >= size:
                break
        except requests.exceptions.RequestException as e:
            wait = min(60, 5 * attempt)
            print(f"\n  connection dropped ({type(e).__name__}); resuming in {wait}s "
                  f"[attempt {attempt}/{retries}, {os.path.getsize(dest) / 1e6 if os.path.exists(dest) else 0:.0f} MB so far]")
            time.sleep(wait)
    else:
        sys.exit(f"Gave up on {key} after {retries} attempts. Run the same command again to continue.")

    if checksum.startswith("md5:"):
        if md5sum(dest) != checksum[4:]:
            os.remove(dest)
            sys.exit(f"Checksum mismatch on {key}; deleted it. Run again to re-download.")
        print(f"  [ok]   {key} verified")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/caries_raw")
    ap.add_argument("--include-full", action="store_true",
                    help="Also download Dataset.zip (not needed for training)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f"Fetching file list from Zenodo record {ZENODO_RECORD_ID} ...")
    files = get_file_list()
    if not args.include_full:
        files = [f for f in files if f["key"] != "Dataset.zip"]
    for f in files:
        print(f"  - {f['key']} ({f.get('size', 0) / 1e6:.1f} MB)")
    for f in files:
        download_file(f, args.out)

    for fname in sorted(os.listdir(args.out)):
        if not fname.lower().endswith(".zip"):
            continue
        if fname == "Dataset.zip" and not args.include_full:
            continue
        marker = os.path.join(args.out, f".{fname}.extracted")
        if os.path.exists(marker):
            print(f"  [skip] {fname} already extracted")
            continue
        print(f"Unzipping {fname} ...")
        with zipfile.ZipFile(os.path.join(args.out, fname)) as zf:
            zf.extractall(args.out)
        open(marker, "w").close()

    print(f"\nDone. Dataset is in: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.RequestException as e:
        print(f"Network error while contacting Zenodo: {e}\nRun the same command again; it resumes.", file=sys.stderr)
        sys.exit(1)
