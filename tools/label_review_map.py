"""Map the hashed image IDs in results/paper/label_review_241.csv back to real file names, on the machine
that holds the restricted dataset (Kaggle or the clinic laptop). Output stays local: it names patient photos.

    python tools/label_review_map.py --raw-dir data/oral_cancer_raw --out label_review_241_files.csv

For a BLIND review, give the clinician only the 'file' column (no current label, no model answer)."""
import argparse, glob, hashlib, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="results/paper/label_review_241.csv")
ap.add_argument("--raw-dir", default="data/oral_cancer_raw")
ap.add_argument("--out", default="label_review_241_files.csv")
a = ap.parse_args()
want = pd.read_csv(a.csv)
files = [p for p in glob.glob(os.path.join(a.raw_dir, "**", "*"), recursive=True)
         if p.lower().endswith((".jpg", ".jpeg", ".png"))]
h = {hashlib.sha1(os.path.splitext(os.path.basename(p))[0].lower().encode()).hexdigest()[:12]: p for p in files}
want["file"] = want.image_hash.map(h)
print(f"matched {want.file.notna().sum()} / {len(want)}")
want.to_csv(a.out, index=False)
want[["file"]].sample(frac=1, random_state=0).to_csv(a.out.replace(".csv", "_blind.csv"), index=False)
print("blind list (file names only, shuffled):", a.out.replace(".csv", "_blind.csv"))
