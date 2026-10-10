# Runbook

Everything runs on Kaggle (GPU T4 x2, about 30 GPU hours a week). Each notebook is run in commit mode
(**Save Version → Save & Run All**), so closing the browser or losing the internet does not stop it.

## One-time setup

1. Zip this folder and upload it to Kaggle as a **private dataset** named `oral-health-dataset`.
   For updates, use **New Version** on the same dataset.
2. Kaggle → Add-ons → **Secrets** → `ZENODO_ACCESS_TOKEN` (the token from the Zenodo approval email for the
   oral cancer data). Never paste it into a cell or a file.
3. Optional but saves about 1.5 h: the oral cancer image cache (`data/oral_cancer_cache`, 512 px crops) as a
   second **private** dataset. If it is missing or broken, the run rebuilds it from Zenodo automatically.

## Oral cancer: `notebooks/kaggle_oral_cancer_cv.ipynb`

- **Inputs:** `oral-health-dataset` and the cache dataset.
- **Secret:** `ZENODO_ACCESS_TOKEN`.
- **Settings:** GPU T4 x2, Internet on.
- **Time:** about 6.5 h.

Runs the metadata-only baseline, then experiments E0–E3 with 5-fold patient-level CV, two folds at a time.
It refreshes the paper tables after every experiment.

Download from the Output tab:
- `results_overnight.zip`: metrics, tables, logs. Safe to commit.
- `oral_cancer_cv_models.zip`: weights. Keep private.
- `oral_cancer_galleries.zip`: patient photos with Grad-CAM. Keep private.

| Experiment | Configuration |
|---|---|
| E0 | EfficientNet-B4 + CBAM, image only, 380 px |
| E1 | E0 + risk factors |
| E2 | E1 at 448 px |
| E3 | ConvNeXt-Tiny + CBAM + risk factors, 384 px |
| Ensemble | mean calibrated probabilities of E1–E3 (computed from saved predictions) |

## Caries: `notebooks/kaggle_caries_full.ipynb`

- **Input:** `oral-health-dataset` only. No secret needed.
- **Settings:** GPU T4 x2, Internet on.
- **Time:** about 5–7 h.

Downloads the public dataset, includes the caries-free images as negatives, and trains YOLOv8s (640 px, the
authors' setting) and YOLO11s (1024 px). It evaluates both with and without test-time augmentation and shows
the prediction galleries. If time runs out, the best saved epoch is evaluated.

## After a run

1. Unzip `results_*.zip` into this folder. The folders merge and nothing is overwritten.
2. Regenerate the tables and figures:
   ```
   python tools/cv_summary.py
   python tools/screening_summary.py
   python tools/paper_figures.py --out results/paper
   python tools/collect_results.py
   ```
3. Copy any changed figures from `results/paper/` to `paper/overleaf/figures/` and recompile the paper.
4. Commit `results/` and the code. Never commit data, caches, weights or galleries; `.gitignore` blocks them.

## Fallbacks built into `tools/overnight.py`

| Problem | What happens |
|---|---|
| Attached cache missing, broken or zipped | next option, last resort full rebuild from Zenodo |
| Zenodo token missing or refused | oral cancer skipped, caries still runs |
| Image names don't match the patient table | oral cancer stops (no leaky image-level split) |
| Fold runs out of GPU memory | fresh restart at batch 8 |
| Fold crashes or hangs | resume from last checkpoint, then retry alone on one GPU |
| Two-GPU YOLO run fails | single-GPU rerun |
| Time runs out | no new fold started; caries evaluates its best saved epoch |
| Session killed | `results_overnight.zip` is refreshed after every step |

## Rules

- The oral cancer data are CC BY-NC-ND. Every Kaggle notebook and dataset built from them stays **private**.
- No tokens in notebooks or files: use Kaggle Secrets.
- No weights or images on GitHub.
