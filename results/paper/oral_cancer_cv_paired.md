**Paired comparison with EfficientNet-B4 + CBAM (380 px) on identical out-of-fold images (patient-level paired bootstrap, 2000 resamples; exact McNemar test on per-image correctness)**

| Model vs reference | Paired images | ΔMacro-F1 [95% CI] | p (bootstrap) | ΔAUC [95% CI] | Discordant (model / ref right) | p (McNemar) |
|---|---|---|---|---|---|---|
| ConvNeXt-T + CBAM + metadata (384 px) | 3000 | +0.041 [+0.013, +0.066] | 0.003 | +0.034 [+0.020, +0.048] | 349 / 246 | 0.0000 |
| EfficientNet-B4 + CBAM + metadata (380 px) | 3000 | +0.004 [-0.027, +0.030] | 0.797 | +0.014 [+0.001, +0.026] | 259 / 248 | 0.6570 |
| EfficientNet-B4 + CBAM + metadata (448 px) | 3000 | +0.026 [-0.004, +0.053] | 0.084 | +0.017 [+0.005, +0.030] | 287 / 225 | 0.0070 |
| Metadata only (gradient boosting) | 3000 | -0.218 [-0.265, -0.167] | 0.000 | -0.141 [-0.178, -0.105] | 372 / 1061 | 0.0000 |
| Metadata only (logistic regression) | 3000 | -0.207 [-0.254, -0.161] | 0.000 | -0.132 [-0.168, -0.102] | 370 / 1103 | 0.0000 |
| Ensemble (image + metadata models) | 3000 | +0.043 [+0.017, +0.068] | 0.001 | +0.040 [+0.029, +0.051] | 275 / 173 | 0.0000 |
