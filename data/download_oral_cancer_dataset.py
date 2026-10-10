"""
Downloads the restricted oral cancer dataset (Piyarathne et al., Oral Oncology 2024,
Zenodo record 10664056) once access has been granted.

Restricted files need a credential. Either works:

  1. The token from the approval email link. The link looks like
     https://zenodo.org/records/10664056?token=eyJhbGciOi...  -> pass everything after "token="
  2. A Zenodo personal access token (zenodo.org -> Account -> Applications ->
     Personal access tokens, scope: deposit:read is enough).

On Kaggle, store it as a secret (Add-ons -> Secrets) named ZENODO_TOKEN or
ZENODO_ACCESS_TOKEN and the notebook passes it through. Never paste it into a
public notebook.

Downloads resume from where they stopped (HTTP Range), and every file is checked
against the MD5 published on the record page.

Licence: CC BY-NC-ND 4.0. Keep any Kaggle dataset you make from these files private.

Usage:
    python data/download_oral_cancer_dataset.py --out data/oral_cancer_raw --token "<link token>"
    python data/download_oral_cancer_dataset.py --out data/oral_cancer_raw --access-token "<personal token>"
"""
import argparse
import hashlib
import os
import sys
import zipfile

import requests
from tqdm import tqdm

RECORD = "10664056"
FILES = {
    "Annotation.json": "b42197d2fb8b5b0ac25ede217cc4e47e",
    "Imagewise_Data.csv": "e846f36f4cb65b890a0fabfcef09f9d8",
    "Patientwise_Data.csv": "659bdd55b9b823befdbeec3ddd750e32",
    "Images.zip": "7368370e5e49d298c1c3dba565d9fdb4",
}


def md5sum(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def candidate_requests(name, link_token, access_token):
    """Every way Zenodo accepts a credential, most likely first. (label, url, params, headers)"""
    api = f"https://zenodo.org/api/records/{RECORD}/files/{name}/content"
    web = f"https://zenodo.org/records/{RECORD}/files/{name}"
    c = []
    if access_token:
        c.append(("API + bearer token", api, {}, {"Authorization": f"Bearer {access_token}"}))
        c.append(("API + access_token param", api, {"access_token": access_token}, {}))
    if link_token:
        c.append(("web link + token", web, {"download": "1", "token": link_token}, {}))
        c.append(("API + link token", api, {"token": link_token}, {}))
    return c


def _is_file_response(r):
    return r.status_code in (200, 206) and "text/html" not in r.headers.get("content-type", "")


def find_working_method(name, link_token, access_token):
    """Probe each method with a 1-byte range request; return the first that serves the file."""
    tried = []
    for label, url, params, headers in candidate_requests(name, link_token, access_token):
        h = dict(headers, Range="bytes=0-0")
        try:
            with requests.get(url, params=params, headers=h, stream=True, timeout=60) as r:
                ok = _is_file_response(r)
                tried.append(f"{label}: HTTP {r.status_code}, {r.headers.get('content-type', '?')}")
        except requests.exceptions.RequestException as e:
            ok = False
            tried.append(f"{label}: {type(e).__name__}")
        if ok:
            print(f"  access OK via {label}")
            return url, params, headers
    raise PermissionError(
        "Zenodo did not serve the file with any method:\n    " + "\n    ".join(tried) +
        "\n\nMost likely causes:\n"
        "  - The personal token belongs to a different Zenodo account than the one that was granted\n"
        "    access. Log in to the account that received the approval email and create the token there.\n"
        "  - Access was granted to an email address, not an account. Then use the link from the\n"
        "    approval email instead: pass the part after 'token=' as ZENODO_TOKEN.\n"
        "  - The token was revoked or mistyped (no spaces or quotes in the Kaggle secret).")


def download(name, out_dir, link_token=None, access_token=None, retries=5):
    dest = os.path.join(out_dir, name)
    expected = FILES[name]
    if os.path.exists(dest) and md5sum(dest) == expected:
        print(f"  [ok]   {name} already downloaded and verified")
        return dest

    # a web page saved by an earlier failed attempt is not a partial download
    if os.path.exists(dest):
        with open(dest, "rb") as f:
            if f.read(64).lstrip().lower().startswith((b"<!doctype", b"<html")):
                os.remove(dest)

    # probe per file: a 1-byte request, so a wrong credential fails in seconds
    url, params, headers = find_working_method(name, link_token, access_token)

    for attempt in range(1, retries + 1):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        h = dict(headers)
        if have:
            h["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, params=params, headers=h, stream=True, timeout=60) as r:
                if r.status_code == 416:  # already complete
                    break
                if not _is_file_response(r):
                    raise PermissionError(f"Zenodo stopped serving {name} (HTTP {r.status_code}).")
                mode = "ab" if (have and r.status_code == 206) else "wb"
                if mode == "wb":
                    have = 0
                total = have + int(r.headers.get("content-length", 0))
                with open(dest, mode) as f, tqdm(total=total, initial=have, unit="B",
                                                 unit_scale=True, desc=name) as bar:
                    for block in r.iter_content(chunk_size=1 << 20):
                        f.write(block)
                        bar.update(len(block))
            break
        except PermissionError:
            raise
        except requests.exceptions.RequestException as e:
            print(f"  network error on {name} (attempt {attempt}/{retries}): {e} -- resuming")
    else:
        raise RuntimeError(f"Gave up on {name} after {retries} attempts. Re-run to resume.")

    got = md5sum(dest)
    if got != expected:
        raise RuntimeError(f"MD5 mismatch for {name}: got {got}, expected {expected}. "
                           f"Delete {dest} and re-run.")
    print(f"  [ok]   {name} verified")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/oral_cancer_raw")
    ap.add_argument("--token", default=os.environ.get("ZENODO_TOKEN"),
                    help="Token from the access-approval email link")
    ap.add_argument("--access-token", default=os.environ.get("ZENODO_ACCESS_TOKEN"),
                    help="Zenodo personal access token")
    ap.add_argument("--delete-zip", action="store_true",
                    help="Delete Images.zip after extraction (needed on Kaggle's 20 GB disk)")
    ap.add_argument("--skip-images", action="store_true",
                    help="Fetch only the JSON/CSV files (quick check that the token works)")
    args = ap.parse_args()

    if not (args.token or args.access_token):
        sys.exit("No credential. Pass --token or --access-token, or set ZENODO_TOKEN / ZENODO_ACCESS_TOKEN.")

    os.makedirs(args.out, exist_ok=True)
    names = [n for n in FILES if not (args.skip_images and n == "Images.zip")]
    # small files first, so a bad token fails in seconds rather than after 5.9 GB
    zpath = os.path.join(args.out, "Images.zip")
    marker = os.path.join(args.out, ".images_extracted")
    for name in sorted(names, key=lambda n: n == "Images.zip"):
        if name == "Images.zip" and os.path.exists(marker):
            continue
        download(name, args.out, args.token, args.access_token)

    if os.path.exists(marker):
        print("Images already extracted.")
    elif os.path.exists(zpath):
        print("Extracting Images.zip ...")
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(os.path.join(args.out, "images"))
        open(marker, "w").close()
        if args.delete_zip:
            os.remove(zpath)
            print("Extracted and removed Images.zip.")
        else:
            print("Extracted. Delete Images.zip to free 5.9 GB (or re-run with --delete-zip).")

    print(f"\nDone. Data in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
