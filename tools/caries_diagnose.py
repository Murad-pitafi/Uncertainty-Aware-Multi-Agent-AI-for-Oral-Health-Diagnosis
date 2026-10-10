"""
Counts the caries benchmark images per split, on CPU, without training: images listed in
the COCO files, images on disk, images matched, and examples of any that don't match.
Answers why the test set had 232 images rather than the paper's 631.

Usage:
    python tools/caries_diagnose.py --data-root data/caries_raw
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from caries_agent.coco_utils import find_benchmark_root, list_coco_files, load_benchmark  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/caries_raw")
    args = ap.parse_args()
    print("All COCO files under", args.data_root)
    for p, ni, na in list_coco_files(args.data_root):
        print(f"  {ni:6d} images | {na:6d} boxes | {p}")
    bench = find_benchmark_root(args.data_root)
    print("\nBenchmark root:", bench)
    for dp, dirs, files in sorted(os.walk(bench)):
        n = sum(f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")) for f in files)
        if n or any(f.endswith(".json") for f in files):
            print(f"  {os.path.relpath(dp, bench):40s} {n:6d} images  {[f for f in files if f.endswith('.json')]}")
    print()
    for split in ("train", "valid", "test"):
        load_benchmark(args.data_root, split)


if __name__ == "__main__":
    main()
