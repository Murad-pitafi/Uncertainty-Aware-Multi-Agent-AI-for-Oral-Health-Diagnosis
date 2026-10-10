"""
Downloads MIRIAD (4.4M medical QA pairs) from HuggingFace and filters down to
the dentistry-relevant subset, matching the proposal's "MIRIAD dataset with
dentistry subset prioritized" (Section 11.2).

Fully open access — no gated approval, just a HuggingFace account (or none,
for public datasets).

Usage:
    python src/llm_finetune/prepare_miriad_dataset.py --out data/miriad_dental.jsonl
"""
import argparse
import json
import os

from datasets import load_dataset

DENTAL_KEYWORDS = [
    "tooth", "teeth", "dental", "dentist", "dentistry", "caries", "cavity",
    "gum", "gingiv", "periodont", "oral cavity", "mouth", "molar", "incisor",
    "enamel", "plaque", "tartar", "oral cancer", "oral lesion", "mandible",
    "maxilla", "orthodont", "endodont", "root canal",
]


def is_dental(example, text_fields):
    text = " ".join(str(example.get(f, "")) for f in text_fields).lower()
    return any(kw in text for kw in DENTAL_KEYWORDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/miriad_dental.jsonl")
    ap.add_argument("--max-examples", type=int, default=None,
                     help="Cap total examples scanned (for a quick test run)")
    ap.add_argument("--question-field", default="question")
    ap.add_argument("--answer-field", default="answer")
    ap.add_argument("--resume", action="store_true",
                     help="Resume from where a previous interrupted run left off, using the "
                          "sidecar .progress file — use this after a dropped connection or "
                          "crash instead of rescanning from row 0")
    args = ap.parse_args()

    progress_path = args.out + ".progress"
    already_scanned = 0
    kept = 0

    if args.resume and os.path.exists(progress_path):
        with open(progress_path) as f:
            state = json.load(f)
        already_scanned = state["scanned"]
        kept = state["kept"]
        print(f"Resuming: skipping the first {already_scanned:,} already-scanned rows "
              f"({kept:,} dental examples kept so far).")
    elif args.resume:
        print("--resume was set but no .progress file found — starting fresh.")

    print("Loading MIRIAD from HuggingFace (miriad/miriad-4.4M)...")
    print("This streams rather than downloading all 4.4M rows up front.")
    ds = load_dataset("miriad/miriad-4.4M", split="train", streaming=True)

    text_fields = [args.question_field, args.answer_field]
    scanned = 0
    file_mode = "a" if (args.resume and already_scanned > 0) else "w"

    with open(args.out, file_mode) as f:
        for example in ds:
            scanned += 1

            # Fast-forward past rows we already processed in a prior run.
            if scanned <= already_scanned:
                continue

            if args.max_examples and scanned > args.max_examples:
                break

            if is_dental(example, text_fields):
                record = {
                    "question": example.get(args.question_field, ""),
                    "answer": example.get(args.answer_field, ""),
                }
                f.write(json.dumps(record) + "\n")
                kept += 1

            # Flush to disk + save progress every 10k rows — this is what makes --resume
            # possible: if the connection drops or the kernel dies, you lose at most 10k
            # scanned rows of progress, not the whole run.
            if scanned % 10000 == 0:
                f.flush()
                os.fsync(f.fileno())
                with open(progress_path, "w") as pf:
                    json.dump({"scanned": scanned, "kept": kept}, pf)

            if scanned % 100000 == 0:
                print(f"  scanned {scanned:,} | kept {kept:,} dental examples")

    # final progress save
    with open(progress_path, "w") as pf:
        json.dump({"scanned": scanned, "kept": kept}, pf)

    print(f"\nDone. Scanned {scanned:,} examples, kept {kept:,} dentistry-relevant ones.")
    print(f"Output: {args.out}")
    print("\nNOTE: MIRIAD's actual field names may differ from 'question'/'answer' — "
          "run `python -c \"from datasets import load_dataset; ds=load_dataset('miriad/miriad-4.4M', split='train', streaming=True); print(next(iter(ds)))\"` "
          "first to confirm the schema and adjust --question-field/--answer-field if needed.")


if __name__ == "__main__":
    main()
