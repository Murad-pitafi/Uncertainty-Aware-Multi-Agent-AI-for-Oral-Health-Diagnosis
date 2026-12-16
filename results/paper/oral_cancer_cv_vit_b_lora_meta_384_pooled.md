**C5 ViT-B/16 (supervised) + LoRA + risk factors (384 px): pooled out-of-fold results, 3000 images, 714 patients, 2000 patient-level bootstrap resamples**

| Metric | Pooled OOF | 95% CI (patient bootstrap) |
|---|---|---|
| Accuracy | 0.708 | [0.681, 0.733] |
| Macro precision | 0.694 | [0.653, 0.731] |
| Macro recall | 0.646 | [0.605, 0.685] |
| Macro-F1 | 0.665 | [0.626, 0.699] |
| Macro AUC (OvR) | 0.878 | [0.861, 0.895] |
| Screening sensitivity (OPMD+OCA) | 0.838 | [0.807, 0.867] |
| Screening specificity | 0.731 | [0.694, 0.765] |
