**Pooled out-of-fold results, 5-fold patient-level CV (3,000 images, 714 patients)**

| Model                      |   Accuracy |   Precision (macro) |   Recall (macro) |   AUC (macro, OvR) |
|:---------------------------|-----------:|--------------------:|-----------------:|-------------------:|
| C1 DINOv2-B + LoRA         |      0.727 |               0.751 |            0.653 |              0.885 |
| C6 DINOv2-B full fine-tune |      0.708 |               0.706 |            0.666 |              0.89  |
| C7 ViT-B/16 full fine-tune |      0.707 |               0.691 |            0.655 |              0.884 |
| C5 ViT-B/16 + LoRA         |      0.708 |               0.694 |            0.646 |              0.878 |
| C3 BiomedCLIP + LoRA       |      0.661 |               0.683 |            0.566 |              0.847 |

**Per class: C1 DINOv2-B + LoRA**

| Class       |   Precision |   Recall |   AUC |   Images |
|:------------|------------:|---------:|------:|---------:|
| Healthy     |       0.707 |    0.711 | 0.9   |      729 |
| Benign      |       0.674 |    0.631 | 0.863 |      748 |
| OPMD        |       0.755 |    0.811 | 0.876 |     1394 |
| Oral cancer |       0.868 |    0.457 | 0.904 |      129 |

**Per class: C6 DINOv2-B full fine-tune**

| Class       |   Precision |   Recall |   AUC |   Images |
|:------------|------------:|---------:|------:|---------:|
| Healthy     |       0.723 |    0.669 | 0.894 |      729 |
| Benign      |       0.63  |    0.583 | 0.848 |      748 |
| OPMD        |       0.735 |    0.806 | 0.866 |     1394 |
| Oral cancer |       0.736 |    0.605 | 0.952 |      129 |

