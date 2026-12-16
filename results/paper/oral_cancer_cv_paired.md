**Paired comparison with EfficientNet-B4 + CBAM (380 px) on identical out-of-fold images (patient-level paired bootstrap, 2000 resamples; exact McNemar test on per-image correctness)**

| Model vs reference | Paired images | ΔMacro-F1 [95% CI] | p (bootstrap) | ΔAUC [95% CI] | Discordant (model / ref right) | p (McNemar) |
|---|---|---|---|---|---|---|
| C3 BiomedCLIP + LoRA + risk factors (224 px) | 3000 | +0.012 [-0.028, +0.049] | 0.634 | +0.014 [-0.004, +0.029] | 359 / 340 | 0.4960 |
| ConvNeXt-T + CBAM + metadata (384 px) | 3000 | +0.041 [+0.013, +0.066] | 0.003 | +0.034 [+0.020, +0.048] | 349 / 246 | 0.0000 |
| C6 DINOv2-B full fine-tune + risk factors (448 px) | 3000 | +0.099 [+0.066, +0.130] | 0.000 | +0.056 [+0.042, +0.070] | 435 / 274 | 0.0000 |
| C1 DINOv2-B + LoRA + risk factors (448 px) | 3000 | +0.101 [+0.065, +0.134] | 0.000 | +0.052 [+0.037, +0.066] | 454 / 238 | 0.0000 |
| EfficientNet-B4 + CBAM + metadata (380 px) | 3000 | +0.004 [-0.027, +0.030] | 0.797 | +0.014 [+0.001, +0.026] | 259 / 248 | 0.6570 |
| EfficientNet-B4 + CBAM + metadata (448 px) | 3000 | +0.026 [-0.004, +0.053] | 0.084 | +0.017 [+0.005, +0.030] | 287 / 225 | 0.0070 |
| Metadata only (gradient boosting) | 3000 | -0.218 [-0.265, -0.167] | 0.000 | -0.141 [-0.178, -0.105] | 372 / 1061 | 0.0000 |
| Metadata only (logistic regression) | 3000 | -0.207 [-0.254, -0.161] | 0.000 | -0.132 [-0.168, -0.102] | 370 / 1103 | 0.0000 |
| C7 ViT-B/16 (supervised) full fine-tune + risk factors (384 px) | 3000 | +0.086 [+0.051, +0.121] | 0.000 | +0.050 [+0.037, +0.063] | 394 / 238 | 0.0000 |
| C5 ViT-B/16 (supervised) + LoRA + risk factors (384 px) | 3000 | +0.080 [+0.052, +0.109] | 0.000 | +0.045 [+0.031, +0.058] | 393 / 232 | 0.0000 |
| Ensemble (image + metadata models) | 3000 | +0.043 [+0.017, +0.068] | 0.001 | +0.040 [+0.029, +0.051] | 275 / 173 | 0.0000 |
