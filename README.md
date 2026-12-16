<div align="center">

# Uncertainty-Aware Multi-Agent AI for Oral Health Diagnosis

**An agentic multi-agent AI framework with uncertainty awareness for oral health diagnostics in low-resource healthcare settings**

Tariq Jamil Saifullah Khanzada<sup>1</sup> · Muhammad Farrukh Shahid<sup>2</sup> · Muhammad Murad<sup>2</sup> · Muhammad Ahmed<sup>2</sup>

<sup>1</sup> Faculty of Computing and Information Technology, King Abdulaziz University, Jeddah, Saudi Arabia<br>
<sup>2</sup> Department of Artificial Intelligence and Data Science, FAST-NUCES, Karachi, Pakistan

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25293696.svg)](https://doi.org/10.5281/zenodo.25293696)
[![License: MIT](https://img.shields.io/badge/License-MIT-2a6fb0.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2f8f5b.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-c27c0e.svg)](https://pytorch.org)
[![Evaluation](https://img.shields.io/badge/Evaluation-patient--level%205--fold-6b4fa0.svg)](#evaluation-protocol)
[![Reporting](https://img.shields.io/badge/Reporting-TRIPOD%2BAI-52606d.svg)](#reproducing-the-article)

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Framework overview">
</p>

Oral cancer is often found late where the first look inside the mouth is rarely a specialist's. This
framework reads ordinary oral photographs, **knows when its own answer should not be trusted**, and is
**governed over its whole life cycle**, from the data it learns from to every action it takes in the clinic.

<table>
<tr>
<td align="center"><b>0.727</b><br><sub>four-class accuracy<br>[0.701, 0.750]</sub></td>
<td align="center"><b>0.885</b><br><sub>macro AUC<br>[0.866, 0.902]</sub></td>
<td align="center"><b>0.746</b><br><sub>accuracy with<br>patient context</sub></td>
<td align="center"><b>0.861</b><br><sub>accuracy on the 59% of<br>photographs it decides</sub></td>
<td align="center"><b>0.927</b><br><sub>sensitivity for<br>any lesion</sub></td>
<td align="center"><b>−78%</b><br><sub>suspicious lesions closed<br>without review</sub></td>
</tr>
</table>

<sub>Patient-level five-fold cross-validation on 3,000 photographs from 714 patients, pooled out-of-fold, 95% patient-bootstrap intervals.</sub>

---

## Contents

- [Highlights](#highlights)
- [Framework](#framework)
- [Results](#results)
- [Governance](#governance)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
- [Reproducing the article](#reproducing-the-article)
- [Training from scratch](#training-from-scratch)
- [Citation](#citation)

## Highlights

- **Foundation model, lightly adapted.** DINOv2 ViT-B/14 with low-rank adaptation (LoRA) trains about 1% of
  its weights and fuses each photograph with five routinely recorded risk factors.
- **A fair comparison.** Ten configurations, including DINOv3, supervised ViTs, ConvNeXt-V2, full
  fine-tuning, BiomedCLIP and three data-pipeline variants, all on identical patient folds with paired
  bootstrap tests.
- **An explained ceiling.** Error analysis traces the accuracy limit to ambiguous labels between benign
  lesions, OPMD and healthy mucosa, not to the models.
- **Uncertainty that is useful.** Calibrated confidence (ECE 0.017) drives referral, conformal prediction
  sets give coverage guarantees per class, and a drift test watches the input stream.
- **Governance built in.** Data and training audits, a release gate with pre-specified criteria, run-time
  authorisation of every action and monitoring, all in one signed ledger mapped to the NIST AI RMF.
- **Fully traceable.** Out-of-fold predictions, the patient fold assignment and every governance record are
  in this repository, and one script regenerates all supplementary tables and figures.

## Framework

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Framework">
</p>

| Agent | What it does | Model |
|---|---|---|
| Oral cancer agent | Classifies healthy mucosa, benign lesion, OPMD or oral cancer | DINOv2-B with LoRA (r = 16) and a risk-factor network |
| Uncertainty module | Calibrates, decides or refers, builds prediction sets, tests for drift | Temperature scaling, threshold 0.7, conformal sets, MMD |
| Explanation agent | Explains each finding in plain language for the clinician | MedGemma-4B, grounded in the diagnostic agent's output |
| Caries agent | Detects caries in permanent and primary teeth | YOLO11s at 1024 px |
| Governance layer | Audits, releases, authorises and monitors | Python policy engine with Ed25519-signed receipts |

<details>
<summary><b>Pipeline for one patient's visit</b></summary>
<p align="center"><img src="assets/pipeline.png" width="80%" alt="Pipeline"></p>
</details>

## Results

### Model comparison

All configurations use the five risk factors and the same patient folds. Δ is the paired difference in
accuracy from C1.

| ID | Configuration | Accuracy | Macro AUC | Δ accuracy |
|---|---|:---:|:---:|:---:|
| **C1** | **DINOv2-B, LoRA (main)** | **0.727** | 0.885 | |
| C9 | DINOv3-B, LoRA | 0.716 | 0.891 | −0.010 |
| C6 | DINOv2-B, full fine-tuning | 0.708 | 0.890 | −0.018 |
| C5 | ViT-B/16 supervised, LoRA | 0.708 | 0.878 | −0.018 |
| C7 | ViT-B/16 supervised, full fine-tuning | 0.707 | 0.884 | −0.020 |
| C8 | ConvNeXt-V2-B, full fine-tuning | 0.700 | 0.873 | −0.027 |
| C3 | BiomedCLIP, LoRA | 0.661 | 0.847 | −0.066 |
| D1 | Colour-safe pipeline with colour constancy | 0.720 | 0.879 | −0.007 |
| D2 | D1 with a noise-robust loss | 0.715 | 0.886 | −0.012 |
| D3 | D1 with lesion guidance | 0.708 | 0.859 | −0.018 |
| | C1 with patient context | **0.746** | 0.902 | +0.019 |

The best classical model on frozen features, LightGBM, reaches 0.653. Splitting by photograph instead of by
patient inflates accuracy by 5 to 6 points on the same features.

<p align="center">
  <img src="assets/model_comparison.png" width="80%" alt="Model comparison">
</p>

### Referral

The agent decides a photograph when its calibrated confidence is at least γ and refers it otherwise.
γ = 0.7 was fixed in the study protocol before any experiment.

| γ | Decided | Accuracy, decided | Accuracy, referred |
|:---:|:---:|:---:|:---:|
| none | 100% | 0.727 | |
| 0.6 | 72.9% | 0.820 | 0.476 |
| **0.7** | **59.1%** | **0.861** | 0.533 |
| 0.8 | 44.6% | 0.901 | 0.586 |
| 0.9 | 24.4% | 0.936 | 0.659 |

<p align="center">
  <img src="assets/referral.png" width="48%" alt="Referral">
  <img src="assets/confusion.png" width="40%" alt="Confusion matrix">
</p>

<details>
<summary><b>ROC curves and training behaviour</b></summary>
<p align="center"><img src="assets/roc.png" width="85%" alt="ROC"></p>
<p align="center"><img src="assets/training_curves.png" width="85%" alt="Training curves"></p>
</details>

### Explanation and caries agents

| Explanation agent (grounded) | ROUGE-L | chrF | BERTScore | Released by governance |
|---|:---:|:---:|:---:|:---:|
| MedGemma-4B | **0.492** | **0.508** | **0.390** | 100% |
| Qwen2.5-VL-3B | 0.339 | 0.252 | 0.255 | 99.9% |

| Caries agent (628 test photographs, 396 caries-free) | mAP@0.5 | mAP@0.5:0.95 |
|---|:---:|:---:|
| YOLO11s, 1024 px, test-time augmentation | **0.849** | **0.680** |
| YOLOv8s, 640 px, our reproduction | 0.803 | 0.637 |

## Governance

<p align="center">
  <img src="assets/governance.png" width="85%" alt="Run-time governance">
</p>

| Test | Result |
|---|---|
| Replay of 3,000 real predictions | Suspicious lesions closed without review fell from 283 to 61 |
| 360 scenario actions | 100% correct verdicts. Role checks alone let 61.5% of violations through |
| Monitoring, 20 runs per stream | No false alarm on clean data. Every broken pipeline and case-mix shift caught, median delay two windows |
| Ledger tampering, 11 kinds × 100 | 1,100 of 1,100 detected |

Every check is mapped to NIST AI RMF subcategories in
[`src/governance/policies/nist_map.yaml`](src/governance/policies/nist_map.yaml). The role, rule and
contract policies are versioned files in the same folder, and their hashes are written into every receipt.

## Repository layout

```
├── src/
│   ├── oral_cancer_agent/   data preparation, foundation models with LoRA, training, evaluation
│   ├── caries_agent/        YOLO detectors and the benchmark split loader
│   ├── common/              calibration and result utilities
│   └── governance/          audits, release gate, run-time authorisation, ledger, policies
├── tools/                   experiment runner, analysis, figures and the supplement generator
├── notebooks/               Kaggle notebooks, with executed sessions in notebooks/kaggle_runs
├── configs/                 experiment configurations
├── data/                    dataset download scripts (no data in the repository)
├── results/
│   ├── oral_cancer/         out-of-fold predictions and per-fold results of every configuration
│   ├── paper/               analysis outputs, governance records, patient fold assignment
│   ├── vlm*/                explanation agent results (aggregates only)
│   └── caries/              caries detector results
└── assets/                  figures used in this README
```

`src/llm_finetune/` and `src/vllm_agent/` hold earlier components kept for reference and are not part of
the article.

## Installation

```bash
git clone https://github.com/Murad-pitafi/Uncertainty-Aware-Multi-Agent-AI-for-Oral-Health-Diagnosis.git
cd Uncertainty-Aware-Multi-Agent-AI-for-Oral-Health-Diagnosis
pip install -r requirements.txt
```

Python 3.10 or later. Training needs a CUDA GPU. The experiments ran on two NVIDIA T4 GPUs.

## Data

No images are redistributed here.

| Dataset | Size | Access | Download |
|---|---|---|---|
| Oral cavity images, Piyarathne et al. (2024) | 3,000 photographs, 714 patients | On request, CC BY-NC-ND 4.0, Zenodo 10664056 | `ZENODO_ACCESS_TOKEN=... python data/download_oral_cancer_dataset.py` |
| Intraoral caries images, Faizan et al. (2025) | 6,313 photographs | Open, Zenodo 14827784 | `python data/download_caries_dataset.py` |

## Evaluation protocol

Patients are split into five folds with StratifiedGroupKFold, so no patient appears in more than one of
training, validation and test. Every photograph is predicted once by a model that never saw its patient.
Confidence intervals come from 1,000 patient-level bootstrap resamples, and models are compared with the
paired version of the same bootstrap.

## Reproducing the article

Everything below runs on a laptop from the saved results, with no GPU and no images.

| Article item | Command |
|---|---|
| All Supplementary tables and figures | `python tools/make_supplement.py` |
| Main results and bootstrap intervals | `python tools/paper_v13_numbers.py` |
| Result figures | `FIG_OUT=figures python tools/paper_journal_figures.py` |
| Conformal prediction sets | `python tools/conformal.py` |
| Patient context | `python tools/patient_context.py` |
| Audits, monitoring, tampering | `python tools/lifecycle_eval.py` |
| Run-time replay and scenarios | `python tools/governance_eval.py` |

## Training from scratch

```bash
# any configuration of the article, for example the main model and DINOv3
python tools/overnight.py --experiments C1,C9 --caries none --workers 2
```

Configurations C1 to C9 and D1 to D3 are defined in [`tools/overnight.py`](tools/overnight.py), and
[`notebooks/kaggle_new_experiments.ipynb`](notebooks/kaggle_new_experiments.ipynb) runs them session by
session on Kaggle. A five-fold run of C1 takes about 2.4 hours on two T4 GPUs.

## Citation

```bibtex
@software{khanzada2026oralhealth,
  title   = {An agentic multi-agent AI framework with uncertainty awareness for oral health
             diagnostics in low-resource healthcare settings},
  author  = {Khanzada, Tariq Jamil Saifullah and Shahid, Muhammad Farrukh and
             Murad, Muhammad and Ahmed, Muhammad},
  year    = {2026},
  doi     = {10.5281/zenodo.25293696},
  url     = {https://github.com/Murad-pitafi/Uncertainty-Aware-Multi-Agent-AI-for-Oral-Health-Diagnosis},
  license = {MIT}
}
```

## Acknowledgements

This research work was funded by Institutional Fund Projects under grant no. IPP: 863-611-2026. The authors
gratefully acknowledge technical and financial support provided by the Ministry of Education and King
Abdulaziz University, DSR, Jeddah, Saudi Arabia. We thank Piyarathne et al. and Faizan et al. for making
their datasets available to the research community.

## Licence

Code is released under the [MIT licence](LICENSE). The datasets keep their own licences.
