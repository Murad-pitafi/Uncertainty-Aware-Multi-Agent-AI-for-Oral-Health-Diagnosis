"""
Merges every result.json from every machine into paper-ready tables.

Workflow:
  1. Laptop runs write to results/ in the repo automatically.
  2. On Kaggle, the notebooks zip results/ at the end. Download it and unzip into the
     repo's results/ folder (folders merge; nothing is overwritten, every run has its own folder).
  3. python tools/collect_results.py

Outputs in results/paper/:
  all_runs.csv            every run, every metric, with machine and git commit
  table_main.md / .tex    one row per agent and model (latest run unless --best)
  table_oral_cancer_per_class.md / .tex
  table_calibration.md / .tex
  run_provenance.md       which machine, GPU and commit produced each number in the main table
  figures/                the figures from the runs in the main table, renamed by agent and model

Usage:
  python tools/collect_results.py            # latest run per agent/model
  python tools/collect_results.py --best     # best F1 (or mAP50) per agent/model
"""
import argparse
import glob
import json
import os
import shutil

import pandas as pd

MAIN_COLS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
             ("iou", "IoU"), ("auc", "AUC"), ("map50", "mAP@0.5")]
AGENT_NAMES = {"caries": "Caries", "oral_cancer": "Oral cancer", "gingivitis": "Gingivitis",
               "llm": "Conversational LLM", "vlm": "Vision-language", "self_awareness": "Self-awareness"}
class _Names(dict):
    """Readable model names; oral cancer variants like efficientnet_b4_cbam_meta_448 are spelled out."""

    def get(self, m, default=None):
        if m in self:
            return self[m]
        import re
        g = re.match(r"^(efficientnet_b4|efficientnet_v2_s|convnext_tiny)_cbam(_meta)?(?:_(\d+))?$", str(m))
        if g:
            bb = {"efficientnet_b4": "EfficientNet-B4", "efficientnet_v2_s": "EfficientNetV2-S",
                  "convnext_tiny": "ConvNeXt-T"}[g.group(1)]
            return f"{bb} + CBAM" + (" + metadata" if g.group(2) else "") + (f" ({g.group(3)} px)" if g.group(3) else "")
        return default


MODEL_NAMES = _Names({"dinov2_b_lora_meta_448": "C1 DINOv2-B + LoRA + risk factors (448 px)",
                      "dinov2_l_lora_meta_448": "C2 DINOv2-L + LoRA + risk factors (448 px)",
                      "biomedclip_lora_meta_224": "C3 BiomedCLIP + LoRA + risk factors (224 px)",
                      "medsiglip_lora_meta_448": "C4 MedSigLIP + LoRA + risk factors (448 px)",
                      "vit_b_lora_meta_384": "C5 ViT-B/16 (supervised) + LoRA + risk factors (384 px)",
                      "dinov2_b_full_meta_448": "C6 DINOv2-B full fine-tune + risk factors (448 px)",
                      "vit_b_full_meta_384": "C7 ViT-B/16 (supervised) full fine-tune + risk factors (384 px)",
                      "dinov2_b_lora_meta_448_cs": "D1 C1 + colour-safe aug + colour constancy",
                      "dinov2_b_lora_meta_448_cs_gce": "D2 D1 + noise-robust loss (GCE)",
                      "dinov2_b_lora_meta_448_cs_lesion": "D3 D1 + lesion-mask auxiliary loss",
                      "dinov2_b_lora_meta_448_s7": "C1 (init seed 7)",
                      "convnextv2_b_full_meta_384": "C8 ConvNeXt-V2-B full fine-tune + risk factors (384 px)",
                      "dinov3_b_lora_meta_448": "C9 DINOv3-B + LoRA + risk factors (448 px)",
                      "dinov2_b_lora_meta_448_s123": "C1 (init seed 123)",
                      "unet": "U-Net", "yolov8s": "YOLOv8s", "efficientnet_b4_cbam": "EfficientNet-B4 + CBAM",
                      "metadata_logreg": "Metadata only (logistic regression)",
                      "metadata_gbm": "Metadata only (gradient boosting)",
                      "ensemble_meta": "Ensemble (image + metadata models)"})


def load_runs(root):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "**", "result.json"), recursive=True)):
        if os.sep + "paper" + os.sep in path:
            continue
        r = json.load(open(path))
        row = {"agent": r["agent"], "model": r["model"], "eval_split": r.get("eval_split"),
               "timestamp": r["timestamp_utc"], "platform": r["machine"].get("platform"),
               "gpu": r["machine"].get("gpu"), "torch": r["machine"].get("torch"),
               "git_commit": r.get("git_commit"), "notes": r.get("notes", ""), "run_dir": os.path.dirname(path)}
        row.update(r["metrics"])
        row["_extra"] = r.get("extra", {})
        rows.append(row)
    return pd.DataFrame(rows)


def pick(df, best):
    if df.empty:
        return df
    if best:
        key = df["f1"].fillna(df.get("map50"))
        df = df.assign(_key=key).sort_values("_key")
    else:
        df = df.sort_values("timestamp")
    return df.groupby(["agent", "model"], as_index=False).tail(1).sort_values(["agent", "model"])


def fmt(v):
    return "–" if pd.isna(v) else f"{v:.3f}"


def write_table(df, cols, name, out_dir, caption):
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(x) for x in row) + " |" for row in df.values.tolist()]
    open(os.path.join(out_dir, f"{name}.md"), "w", encoding="utf-8").write(f"**{caption}**\n\n" + "\n".join(md) + "\n")
    tex = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
           r"\begin{tabular}{" + "l" * 3 + "c" * (len(cols) - 3) + "}", r"\toprule",
           " & ".join(cols) + r" \\", r"\midrule"]
    tex += [" & ".join(str(x).replace("_", r"\_").replace("%", r"\%") for x in row) + r" \\" for row in df.values.tolist()]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(out_dir, f"{name}.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--best", action="store_true", help="Best F1/mAP per model instead of the latest run")
    args = ap.parse_args()

    runs = load_runs(args.root)
    if runs.empty:
        raise SystemExit(f"No result.json files under {args.root}/")
    out = os.path.join(args.root, "paper")
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    runs.drop(columns=["_extra"]).to_csv(os.path.join(out, "all_runs.csv"), index=False)
    chosen = pick(runs, args.best)

    # Main table
    present = [(k, label) for k, label in MAIN_COLS if k in chosen and chosen[k].notna().any()]
    main = pd.DataFrame({
        "Agent": chosen["agent"].map(lambda a: AGENT_NAMES.get(a, a)),
        "Model": chosen["model"].map(lambda m: MODEL_NAMES.get(m, m)),
        "Eval set": chosen["eval_split"].str.capitalize(),
        **{label: chosen[k].map(fmt) for k, label in present},
    })
    write_table(main, list(main.columns), "table_main", out, "Diagnostic agent performance")

    # Oral cancer per-class
    oc = chosen[chosen.agent == "oral_cancer"]
    if not oc.empty:
        extra = oc.iloc[0]["_extra"]
        model = MODEL_NAMES.get(oc.iloc[0]["model"], oc.iloc[0]["model"])
        rows = [[c, model, fmt(v["precision"]), fmt(v["recall"]), fmt(v["f1-score"]), int(v["support"])]
                for c, v in extra.get("per_class", {}).items()]
        if rows:
            t = pd.DataFrame(rows, columns=["Class", "Model", "Precision", "Recall", "F1", "Test images"])
            write_table(t, list(t.columns), "table_oral_cancer_per_class", out,
                        "Oral cancer agent: per-class results on held-out patients")

    # Calibration
    cal = chosen[chosen["ece_before"].notna()] if "ece_before" in chosen else chosen.iloc[0:0]
    if not cal.empty:
        t = pd.DataFrame({
            "Agent": cal["agent"].map(lambda a: AGENT_NAMES.get(a, a)),
            "Model": cal["model"].map(lambda m: MODEL_NAMES.get(m, m)),
            "Set": cal["eval_split"].str.capitalize(),
            "Temperature": cal["temperature"].map(fmt),
            "ECE before": cal["ece_before"].map(fmt),
            "ECE after": cal["ece_after"].map(fmt),
        })
        write_table(t, list(t.columns), "table_calibration", out, "Confidence calibration (temperature scaling)")

    # Provenance + figures
    prov = ["| Agent | Model | Run | Platform | GPU | torch | Commit |", "|---|---|---|---|---|---|---|"]
    for _, r in chosen.iterrows():
        prov.append(f"| {r.agent} | {r.model} | {r.timestamp} | {r.platform} | {r.gpu} | {r.torch} | {r.git_commit or '–'} |")
        for png in glob.glob(os.path.join(r.run_dir, "*.png")):
            shutil.copy2(png, os.path.join(out, "figures", f"{r.agent}_{r.model}_{os.path.basename(png)}"))
    open(os.path.join(out, "run_provenance.md"), "w", encoding="utf-8").write("\n".join(prov) + "\n")

    print(open(os.path.join(out, "table_main.md"), encoding="utf-8").read())
    print(f"{len(runs)} runs found, {len(chosen)} in the main table. Paper files: {out}")


if __name__ == "__main__":
    main()
