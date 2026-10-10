# From Diagnosis to Deployment

**An Agentic Multi-Agent AI Framework with Self-Awareness for Adaptive Oral Health Diagnostics in Low-Resource Healthcare Settings**

Prof. Dr. Tariq Jamil Saifullah Khanzada (PI), Dr. Muhammad Farrukh Shahid, Murad Pitafi
Funded by the Deanship of Scientific Research (DSR), King Abdulaziz University, Jeddah — Grant No. IPP: 863-611-2026

---

This repository holds the code, evaluation scripts, results and paper source for a multi-agent system that
reads ordinary oral photographs. Each diagnostic agent is validated on its own, and a self-awareness layer
decides from calibrated confidence whether a finding is reported or handed to a clinician.

![Methodology](docs/methodology_diagram.png)

## Headline results

**Oral cancer agent**: patient-level 5-fold cross-validation, 3,000 photographs, 714 patients, no patient in
both training and test. Pooled out-of-fold estimates with patient-bootstrap 95% CIs. Model: pre-specified
ensemble of three image + risk-factor networks (EfficientNet-B4 / ConvNeXt-T with CBAM).

| Task | Result |
|---|---|
| Any lesion vs healthy | sensitivity 0.920, AUC 0.880 [0.856, 0.903] |
| Oral cancer vs rest | AUC 0.927 [0.899, 0.952] |
| Suspicious (OPMD + OCA) vs not | AUC 0.865 [0.842, 0.887], accuracy 0.782 |
| Four classes (Healthy / Benign / OPMD / OCA) | macro AUC 0.874, accuracy 0.689, weighted F1 0.681, macro-F1 0.627 |
| Gain over image-only baseline | +0.043 macro-F1, +0.040 AUC (paired bootstrap p = 0.001; McNemar p < 0.001) |
| Risk factors alone (ablation) | macro-F1 0.377, AUC 0.701 |
| Calibration | ECE 0.034 (pooled, after temperature scaling) |
| Self-awareness gate, confidence ≥ 0.7 (pre-set) | 43% reported automatically at accuracy 0.868, macro-F1 0.804; rest deferred |

**Caries agent**: YOLOv8s, authors' settings, annotated images of the benchmark test split: mAP@0.5 0.823,
mAP@0.5:0.95 0.653 (permanent teeth 0.915, primary teeth 0.730). Full-split evaluation including caries-free
images: `notebooks/kaggle_caries_full.ipynb`.

All tables and figures are in [`results/paper/`](results/paper/). The paper draft is
[`docs/paper_draft.pdf`](docs/paper_draft.pdf), with LaTeX source in [`paper/overleaf/`](paper/overleaf/).

## Repository structure

```
oral-health-agentic-ai/
├── README.md                 this file
├── RUNBOOK.md                how to run everything on Kaggle, step by step
├── LICENSE                   MIT (code only; data and weights are not included)
├── CITATION.cff, .zenodo.json   citation metadata for the GitHub → Zenodo DOI release
├── requirements.txt
│
├── src/
│   ├── oral_cancer_agent/
│   │   ├── data.py           patient linking, leak-safe metadata, cavity crop cache, patient-level splits
│   │   ├── model.py          EfficientNet-B4 / ConvNeXt-T / EfficientNetV2-S + CBAM + risk-factor fusion
│   │   ├── train.py          sqrt-balanced sampling, MixUp/CutMix, EMA, discriminative LR, resumable
│   │   ├── evaluate.py       temperature scaling, metrics, ECE, out-of-fold predictions, galleries
│   │   ├── visualize.py      prediction galleries with Grad-CAM
│   │   └── inspect_dataset.py
│   ├── caries_agent/
│   │   ├── coco_utils.py     benchmark split loader; caries-free images as negatives (labelme-checked)
│   │   ├── train_yolov8.py   presets: paper (YOLOv8s 640) and improved (YOLO11s 1024); --eval-only
│   │   ├── train_unet.py, dataset.py, model.py, evaluate.py   U-Net segmentation baseline
│   ├── common/
│   │   ├── calibration.py    temperature scaling, ECE, reliability plots
│   │   └── results.py        one result.json per run, with GPU, versions, git commit and arguments
│   ├── llm_finetune/         LoRA fine-tuning on the MIRIAD dental subset
│   └── vllm_agent/           Qwen2.5-VL-7B reasoning agent
│
├── tools/
│   ├── overnight.py          unattended Kaggle driver with fallbacks (cache, GPUs, timeouts, budget)
│   ├── cv_summary.py         per-fold, pooled, per-class tables; model comparison; paired tests; ensemble
│   ├── screening_summary.py  binary screening tasks with patient-bootstrap CIs
│   ├── metadata_baseline.py  risk-factors-only ablation (CPU)
│   ├── paper_figures.py      all evaluation figures for the paper
│   ├── caries_diagnose.py    image counts per split, annotation checks
│   ├── caries_gallery.py     ground truth vs detections gallery
│   └── collect_results.py    merges results from every machine into paper tables
│
├── data/
│   ├── download_caries_dataset.py        public, Zenodo 14827784
│   └── download_oral_cancer_dataset.py   restricted, Zenodo 10664056 (token required)
│
├── notebooks/
│   ├── kaggle_oral_cancer_cv.ipynb       5-fold CV of E0–E3 + metadata baseline (≈6.5 h, T4 x2)
│   ├── kaggle_caries_full.ipynb          YOLOv8s + YOLO11s on the full split, TTA, galleries (≈5–7 h)
│   └── archive/                          earlier notebooks, kept for provenance
│
├── configs/                  U-Net and LoRA configs
├── scripts/windows/          laptop setup and run scripts (PowerShell)
│
├── results/
│   ├── oral_cancer/<model>/<run>/   result.json, out-of-fold predictions (hashed IDs), per-fold figures
│   └── paper/                       every table (.md and .tex) and figure used in the paper
│
├── paper/overleaf/           LaTeX source: main.tex, sections/, figures/, references.bib
└── docs/
    ├── methodology_diagram.png / .pdf
    └── paper_draft.pdf
```

## Methodology in brief

1. **Data.** Oral cavity photographs (Piyarathne et al., *Oral Oncology* 2024) with per-patient age, sex,
   smoking, betel quid and alcohol use; intraoral caries photographs (Faizan Ahmed et al., *Scientific Data*
   2025) from Mithi, Sindh.
2. **Preparation.** Every image is linked to its patient through the per-patient table, and the link is checked
   against the recorded image counts. Columns that describe the lesion (diagnosis text, lesion count, image
   count) are never used as inputs. Photographs are cropped to the oral cavity and cached at 512 px. Caries
   boxes are converted to YOLO format using the EXIF-corrected image size.
3. **Agents.**
   - Oral cancer: CBAM attention on an ImageNet backbone, late fusion with a small risk-factor MLP, and an
     ensemble of three configurations.
   - Caries: YOLOv8s at the authors' settings; YOLO11s at 1024 px as the enhanced model.
4. **Self-awareness.** Temperature scaling fitted on each fold's validation patients, then a confidence gate
   (γ = 0.7, set in advance): report or defer. A drift monitor (MMD) is designed but not yet evaluated.
5. **Evaluation.**
   - Stratified group 5-fold CV by patient, with pooled out-of-fold predictions.
   - Patient-bootstrap CIs, paired bootstrap and exact McNemar tests, and a metadata-only ablation.
   - Screening AUCs, ECE, and accuracy against coverage.

The full mathematical formulation is in `paper/overleaf/sections/04_methods.tex`.

## Reproducing the results

Everything runs on Kaggle's free GPUs; see [RUNBOOK.md](RUNBOOK.md). In short:

```bash
# oral cancer: 5-fold CV of all experiments (needs ZENODO_ACCESS_TOKEN as a Kaggle secret)
python tools/overnight.py --experiments E0,E1,E2,E3 --caries none

# caries: both detectors on the full benchmark split
python tools/overnight.py --skip-oral-cancer --caries paper,improved

# tables and figures from the saved predictions (CPU, no data needed)
python tools/cv_summary.py
python tools/screening_summary.py
python tools/paper_figures.py --out results/paper
```

## Data availability

No images, patient data or model weights are in this repository.

- **Caries:** openly available, [Zenodo 14827784](https://zenodo.org/records/14827784).
- **Oral cancer:** CC BY-NC-ND, restricted access, [Zenodo 10664056](https://zenodo.org/records/10664056); request
  it from the authors. Anything derived from it (caches, weights, prediction galleries) must stay private.

`results/` contains only metrics, aggregate figures and out-of-fold predictions with hashed identifiers.

## Citation

See `CITATION.cff`. After the GitHub release is archived on Zenodo, cite the DOI it issues.

## Licence

Code: MIT. Datasets keep their own licences.
