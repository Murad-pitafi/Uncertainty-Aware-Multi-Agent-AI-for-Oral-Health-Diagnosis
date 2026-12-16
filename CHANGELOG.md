# Changelog

## 1.0.0 (final version behind the article)

### Oral cancer agent
- Replaced the ensemble of three convolutional networks with a single DINOv2 ViT-B/14 encoder adapted with
  LoRA (about 1% of the weights trained) and fused with five risk factors. Four-class accuracy rose from
  0.689 to 0.727 and macro AUC from 0.874 to 0.885 under the same patient-level folds.
- Model selection now uses validation accuracy instead of macro-F1.
- Added nine comparison configurations on identical patient folds: BiomedCLIP, supervised ViT-B/16 with
  LoRA and with full fine-tuning, DINOv2 with full fine-tuning, ConvNeXt-V2, DINOv3, and three data-pipeline
  variants (colour-safe augmentation with colour constancy, a noise-robust loss and lesion guidance).
- Added two seed repeats of the main configuration (accuracy 0.723 and 0.726).
- Added patient context, which combines a photograph's prediction with those of the patient's other
  photographs (accuracy 0.746).
- Added classical classifiers on frozen features (best, LightGBM, 0.653) and a test showing that a
  photograph-level split inflates accuracy by 5 to 6 points.

### Uncertainty module
- Renamed from "self-awareness module" to "uncertainty module".
- Temperature scaling per fold (ECE 0.017), referral at the confidence threshold of 0.7 fixed in the study
  protocol, standard and class-conditional conformal prediction sets, and an MMD drift test.

### Governance (new)
- Data audit (eight checks), training audit (ten checks), release gate with pre-specified criteria,
  run-time authorisation adapted from AgentBound, and monitoring with a two-window trigger.
- One Ed25519-signed, hash-chained ledger, with every check mapped to NIST AI RMF subcategories.
- Versioned policies in `src/governance/policies/`.

### Explanation and caries agents
- Explanation agent evaluated with MedGemma-4B and Qwen2.5-VL-3B, zero-shot and grounded in the diagnostic
  agent, scored with ROUGE-L, BLEU, chrF and BERTScore.
- Caries agent moved to YOLO11s at 1024 px and evaluated on the full benchmark test split including
  caries-free photographs (mAP@0.5 0.849).

### Reproducibility
- Out-of-fold predictions of every configuration, the patient fold assignment and all governance records
  are included, with one-way hashed identifiers.
- `tools/make_supplement.py` regenerates every table and figure of the Supplementary Material from these
  files.

### Repository
- Moved the executed Kaggle session notebooks to `notebooks/kaggle_runs/` with descriptive names.
- Removed the outdated paper draft, internal notes, personal setup scripts and archived notebooks.
- Updated the title, authors and affiliations in the README, citation file, licence and Zenodo metadata.

## 0.2.0 (October 2026)
- Evaluation scripts for paper figures and the screening summary.
- Results of the convolutional ensemble under patient-level five-fold cross-validation.

## 0.1.0 (September 2026)
- Initial repository.
