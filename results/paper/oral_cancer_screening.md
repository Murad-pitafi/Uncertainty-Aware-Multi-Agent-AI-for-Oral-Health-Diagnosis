**Oral cancer agent as a screening tool: binary tasks scored from the calibrated four-class probabilities, pooled out-of-fold predictions, fixed threshold 0.5, patient-bootstrap 95\% CIs**

| Model | Task | AUC [95% CI] | Sensitivity | Specificity | Accuracy |
|---|---|---|---|---|---|
| ConvNeXt-T + CBAM + metadata (384 px) | Suspicious (OPMD+OCA) vs not | 0.859 [0.834, 0.881] | 0.777 [0.738, 0.813] | 0.783 [0.747, 0.815] | 0.780 [0.755, 0.804] |
| ConvNeXt-T + CBAM + metadata (384 px) | OCA vs rest | 0.908 [0.869, 0.942] | 0.341 [0.231, 0.458] | 0.997 [0.994, 0.999] | 0.968 [0.956, 0.979] |
| ConvNeXt-T + CBAM + metadata (384 px) | Any lesion vs healthy | 0.881 [0.856, 0.905] | 0.919 [0.903, 0.933] | 0.665 [0.611, 0.717] | 0.857 [0.839, 0.875] |
| EfficientNet-B4 + CBAM + metadata (448 px) | Suspicious (OPMD+OCA) vs not | 0.848 [0.825, 0.872] | 0.779 [0.744, 0.815] | 0.770 [0.737, 0.804] | 0.775 [0.752, 0.801] |
| EfficientNet-B4 + CBAM + metadata (448 px) | OCA vs rest | 0.902 [0.870, 0.933] | 0.349 [0.234, 0.468] | 0.996 [0.993, 0.999] | 0.968 [0.956, 0.978] |
| EfficientNet-B4 + CBAM + metadata (448 px) | Any lesion vs healthy | 0.862 [0.839, 0.885] | 0.908 [0.893, 0.922] | 0.609 [0.554, 0.662] | 0.835 [0.817, 0.853] |
| EfficientNet-B4 + CBAM (380 px) | Suspicious (OPMD+OCA) vs not | 0.822 [0.798, 0.846] | 0.768 [0.735, 0.798] | 0.722 [0.685, 0.756] | 0.745 [0.722, 0.768] |
| EfficientNet-B4 + CBAM (380 px) | OCA vs rest | 0.868 [0.821, 0.913] | 0.256 [0.159, 0.356] | 0.993 [0.989, 0.996] | 0.962 [0.949, 0.973] |
| EfficientNet-B4 + CBAM (380 px) | Any lesion vs healthy | 0.855 [0.828, 0.880] | 0.920 [0.907, 0.933] | 0.593 [0.535, 0.651] | 0.841 [0.821, 0.860] |
| EfficientNet-B4 + CBAM + metadata (380 px) | Suspicious (OPMD+OCA) vs not | 0.838 [0.813, 0.863] | 0.737 [0.698, 0.772] | 0.777 [0.742, 0.809] | 0.757 [0.732, 0.781] |
| EfficientNet-B4 + CBAM + metadata (380 px) | OCA vs rest | 0.906 [0.875, 0.933] | 0.295 [0.171, 0.419] | 0.991 [0.987, 0.994] | 0.961 [0.950, 0.972] |
| EfficientNet-B4 + CBAM + metadata (380 px) | Any lesion vs healthy | 0.852 [0.828, 0.877] | 0.893 [0.876, 0.909] | 0.630 [0.579, 0.684] | 0.829 [0.810, 0.848] |
| Ensemble (image + metadata models) | Suspicious (OPMD+OCA) vs not | 0.865 [0.842, 0.887] | 0.775 [0.739, 0.808] | 0.790 [0.756, 0.823] | 0.782 [0.759, 0.806] |
| Ensemble (image + metadata models) | OCA vs rest | 0.927 [0.899, 0.952] | 0.302 [0.179, 0.417] | 0.999 [0.998, 1.000] | 0.969 [0.958, 0.979] |
| Ensemble (image + metadata models) | Any lesion vs healthy | 0.880 [0.856, 0.903] | 0.920 [0.906, 0.934] | 0.641 [0.587, 0.694] | 0.852 [0.835, 0.869] |
