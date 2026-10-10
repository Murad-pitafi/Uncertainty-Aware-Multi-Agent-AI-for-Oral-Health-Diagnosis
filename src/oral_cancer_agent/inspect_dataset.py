"""
Prints the structure of the downloaded oral cancer dataset so column detection can
be checked before training. Run this once after downloading; if the detected
columns look wrong, pass --image-col / --patient-col / --label-col to train.py.

Usage:
    python src/oral_cancer_agent/inspect_dataset.py --raw-dir data/oral_cancer_raw
"""
import argparse
import json
import os
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oral_cancer_agent.data import detect_columns, index_images, load_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/oral_cancer_raw")
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    for name in ("Imagewise_Data.csv", "Patientwise_Data.csv"):
        p = os.path.join(args.raw_dir, name)
        if os.path.exists(p):
            df = pd.read_csv(p)
            print(f"\n=== {name}: {df.shape[0]} rows x {df.shape[1]} cols ===")
            print(df.head(5).to_string())
            for c in df.columns:
                if df[c].nunique() <= 12:
                    print(f"  {c}: {df[c].value_counts(dropna=False).to_dict()}")

    p = os.path.join(args.raw_dir, "Annotation.json")
    if os.path.exists(p):
        coco = json.load(open(p))
        print(f"\n=== Annotation.json: {len(coco.get('images', []))} images, "
              f"{len(coco.get('annotations', []))} annotations ===")
        print("Categories:", [(c["id"], c["name"]) for c in coco.get("categories", [])])
        cnt = Counter(a["category_id"] for a in coco.get("annotations", []))
        print("Annotations per category:", dict(cnt))
        if coco.get("images"):
            print("Example image entry:", coco["images"][0])

    idx = index_images(args.raw_dir)
    print(f"\nImage files on disk: {len({v for v in idx.values()})}")

    df = pd.read_csv(os.path.join(args.raw_dir, "Imagewise_Data.csv"))
    print("\nColumn detection ->", dict(zip(("image", "patient", "label"), detect_columns(df, idx))))
    print("\n=== Final training table ===")
    load_table(args.raw_dir)


if __name__ == "__main__":
    main()
