# An agentic multi-agent AI framework with uncertainty awareness for oral health diagnostics in low-resource healthcare settings

Tariq Jamil Saifullah Khanzada<sup>1</sup>, Muhammad Farrukh Shahid<sup>2</sup>, Muhammad Murad<sup>2</sup>, Muhammad Ahmed<sup>2</sup>

<sup>1</sup> Faculty of Computing and Information Technology, King Abdulaziz University, Jeddah, Saudi Arabia
<sup>2</sup> Department of Artificial Intelligence and Data Science, FAST-NUCES, Karachi, Pakistan

Funded by the Deanship of Scientific Research, King Abdulaziz University, grant IPP: 863-611-2026.

This repository contains the code, governance policies and saved results behind the article. It lets
anyone check every number in the article and its Supplementary Material, and rerun the experiments on
their own copy of the data.

## What the framework does

- **Oral cancer agent.** DINOv2 ViT-B/14 adapted with LoRA (about 1% of the weights trained), fused with
  five routinely recorded risk factors. Classifies photographs as healthy, benign lesion, oral potentially
  malignant disorder (OPMD) or oral cancer.
- **Uncertainty awareness.** Temperature-scaled confidence, a referral rule fixed in the study protocol
  (confidence 0.7), conformal prediction sets and a drift test.
- **Governance.** Data and training audits, a release gate with pre-specified criteria, run-time
  authorisation of every action and monitoring, all written to one Ed25519-signed, hash-chained ledger
  mapped to the NIST AI Risk Management Framework.
- **Explanation agent.** MedGemma-4B or Qwen2.5-VL-3B, grounded in the oral cancer agent's output.
- **Caries agent.** YOLO11s at 1024 px.

## Main results

Patient-level five-fold cross-validation, 3,000 photographs from 714 patients, pooled out-of-fold
predictions with 95% patient-bootstrap intervals.

| Result | Value |
|---|---|
| Four-class accuracy, C1 (DINOv2-B with LoRA) | 0.727 [0.701, 0.750] |
| Macro AUC | 0.885 [0.866, 0.902] |
| Accuracy with patient context | 0.746 [0.717, 0.772] |
| Referral at confidence 0.7 | 59% of photographs decided at 0.861 accuracy |
| Any-lesion sensitivity | 0.927 |
| Expected calibration error | 0.017 |
| Suspicious lesions closed without review (governance replay) | 283 reduced to 61 |
| Caries detection, mAP@0.5 | 0.849 |

## Repository layout

| Path | Content |
|---|---|
| `src/oral_cancer_agent/` | Data preparation, models, training and evaluation |
| `src/governance/` | Governance engine and versioned policies (`policies/*.yaml`) |
| `tools/` | Experiment runner, analysis scripts and figure scripts |
| `notebooks/` | Kaggle notebooks used to run the experiments |
| `notebooks/kaggle_runs/` | Executed Kaggle sessions 3 to 6, with their logs |
| `data/` | Scripts that download the two datasets |
| `results/oral_cancer/` | Out-of-fold predictions and per-fold results of every configuration |
| `results/paper/` | Analysis outputs, governance records and the patient fold assignment |
| `results/vlm*/`, `results/caries/` | Explanation agent and caries results (aggregates only) |

`src/llm_finetune/` and `src/vllm_agent/` are earlier components (a LoRA-tuned conversational model and a
Qwen2.5-VL-7B reasoning agent) that are kept for reference but are not part of the article.

All patient and image identifiers in `results/` are one-way hashes. No images, image features or model
weights are included.

## Data

The two datasets are not redistributed here.

- **Oral cavity images.** Piyarathne et al. (2024), Zenodo record 10664056, CC BY-NC-ND 4.0, available
  from the authors on request. Set `ZENODO_ACCESS_TOKEN` and run `python data/download_oral_cancer_dataset.py`.
- **Intraoral caries images.** Faizan et al. (2025), Zenodo record 14827784. Run
  `python data/download_caries_dataset.py`.

## Reproducing the article

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

**From the saved results (no GPU, no images needed).**

| Article item | Command |
|---|---|
| Supplementary tables and figures | `python tools/make_supplement.py` |
| Table 3 numbers, bootstrap intervals | `python tools/paper_v13_numbers.py` |
| Figures 5 to 9 | `FIG_OUT=figures python tools/paper_journal_figures.py` |
| Prediction sets (Table 7) | `python tools/conformal.py` |
| Patient context (Section 5.4) | `python tools/patient_context.py` |
| Governance audits, monitoring, tampering | `python tools/lifecycle_eval.py` |
| Run-time governance replay and scenarios | `python tools/governance_eval.py` |

**From scratch (GPU and dataset access needed).** The experiments ran on Kaggle with two NVIDIA T4 GPUs.
`tools/overnight.py` runs any configuration of the article, for example

```bash
python tools/overnight.py --experiments C1,C9 --caries none --workers 2
```

and `notebooks/kaggle_new_experiments.ipynb` runs them session by session. Configurations C1 to C9 and
D1 to D3 are defined in `tools/overnight.py`. A full five-fold run of C1 takes about 2.4 hours on two T4
GPUs.

## What changed in this version

The first public version of this repository (October 2026) reported a pre-specified ensemble of three
convolutional networks. The final version behind the article replaces it and adds the governance layer.
The main changes are listed below, and the full history is in [`CHANGELOG.md`](CHANGELOG.md).

| | October 2026 version | Final version |
|---|---|---|
| Oral cancer model | Ensemble of EfficientNet-B4 and ConvNeXt-T with CBAM | Single DINOv2-B with LoRA and risk factors |
| Four-class accuracy | 0.689 | 0.727 [0.701, 0.750] |
| Macro AUC | 0.874 | 0.885 [0.866, 0.902] |
| Calibration error (ECE) | 0.034 | 0.017 |
| Decided at confidence 0.7 | 43% at 0.868 accuracy | 59% at 0.861 accuracy |
| Models compared | Three CNN variants | Ten configurations, two seed repeats, six classical classifiers |
| Uncertainty | Confidence gate | Calibration, referral, conformal prediction sets, drift test |
| Governance | Not included | Data and training audits, release gate, run-time authorisation, monitoring, signed ledger mapped to the NIST AI RMF |
| Explanation agent | Qwen2.5-VL-7B | MedGemma-4B and Qwen2.5-VL-3B, grounded in the diagnostic agent |
| Caries agent | YOLOv8s, mAP@0.5 0.823 (annotated images only) | YOLO11s at 1024 px, mAP@0.5 0.849 (full test split including caries-free photographs) |

## Licence and citation

Code is released under the MIT licence. Please cite the article if you use it. Citation details are in
`CITATION.cff`.
