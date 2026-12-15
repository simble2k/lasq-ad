# Comparison with low-memory anomaly detection methods (Real-IAD, MVTec AD, VisA)

Same images, splits, scoring (256×256, full frame) and harness for every method; one model per class; seed 0. Real-IAD uses all 5 views (36,465 train / 114,585 test images). The method list and the primary test (AUPRO@5 against every competitor that completed all 30 Real-IAD classes) were frozen on 2026-12-12, before any Real-IAD results were observed. Per-class numbers: `data/sota_lowmem/sota_lowmem_per_class.csv`; provenance: [docs/PROVENANCE.md](../../docs/PROVENANCE.md).

Real-IAD has now been evaluated, so it can no longer serve as a blind test set for subsequent changes.

## Real-IAD, 30 classes (main test)

| Method | AUPRO@5 | AUPRO@30 | Pixel AP | Pixel AUROC | I-AUROC | shared network MiB | per class KiB | total for 30 classes MiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SubspaceAD-G | 91.38 | 97.71 | 46.31 | 99.24 | 90.21 | 1573.2 | 5,857.2 | 1744.7 |
| Comp-INT8 (256 KiB reference) | 90.03 | 97.34 | 43.06 | 99.12 | 87.94 | 124.6 | 252.6 | 132.0 |
| Comp-LDCT-GPTQ4 ★ | 89.16 | 97.11 | 40.28 | 99.06 | 87.59 | 124.6 | 64.0 | 126.5 |
| LocalSubspaceAD-B (re-implemented) | 87.09 | 96.70 | 37.30 | 99.24 | 89.57 | 124.6 | 76,524.4 | 2366.5 |
| AnomalyDINO-S | 81.81 | 93.59 | 33.58 | 98.61 | 89.80 | 84.1 | 1,867,012.3 | 54781.8 |
| PatchCore WRN50 1% | 70.22 | 88.41 | 26.98 | 98.24 | 89.04 | 95.0 | 74,682.5 | 2283.0 |
| STFPM-MobileNetV2 | 64.15 | 86.22 | 20.61 | 97.16 | 81.40 | 0.9 | 972.0 | 29.4 |
| PatchCore-Edge | 55.51 | 80.95 | 18.73 | 96.74 | 84.13 | 0.9 | 6,250.6 | 184.1 |
| PaDiM-Edge | 43.14 | 75.84 | 7.09 | 95.03 | 80.15 | 2.1 | 2,443.9 | 73.7 |
| PatchCore-Lite (paper formula) | 35.05 | 56.90 | 12.94 | 87.36 | 66.20 | 0.9 | 238.1 | 7.9 |
| PaDiM-Lite | 19.34 | 52.99 | 2.00 | 86.24 | 63.85 | 2.1 | 85.8 | 4.6 |

- Ranked by AUPRO@5. Methods evaluated on only 10 Real-IAD classes are reported in the subset table below.

## Real-IAD, 30 classes (main test): Comp-LDCT-GPTQ4 ★ minus each method, AUPRO@5 (pre-registered primary test)

| Method | difference (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SubspaceAD-G | -2.22 | [-2.97, -1.43] | 2/30 | < 0.0001 | LOSS |
| LocalSubspaceAD-B (re-implemented) | +2.07 | [-0.08, +4.31] | 19/30 | 0.0767 | INCONC |
| AnomalyDINO-S | +7.35 | [+5.21, +9.53] | 28/30 | < 0.0001 | WIN |
| PatchCore WRN50 1% | +18.94 | [+15.32, +22.59] | 30/30 | < 0.0001 | WIN |
| STFPM-MobileNetV2 | +25.00 | [+21.08, +28.90] | 30/30 | < 0.0001 | WIN |
| PatchCore-Edge | +33.65 | [+28.84, +38.36] | 30/30 | < 0.0001 | WIN |
| PaDiM-Edge | +46.01 | [+40.68, +51.28] | 30/30 | < 0.0001 | WIN |
| PatchCore-Lite (paper formula) | +54.11 | [+48.80, +59.02] | 30/30 | < 0.0001 | WIN |
| PaDiM-Lite | +69.81 | [+65.16, +74.21] | 30/30 | < 0.0001 | WIN |

- Classes are treated as the independent unit: 10,000 bootstrap resamples over classes, two-sided Wilcoxon signed-rank test on per-class differences, and Holm correction across the methods in this table. WIN / LOSS require the 95% CI to exclude 0 and Holm-adjusted p < 0.05; EQUIV requires the 95% CI to lie within ±0.50 pp.

## Real-IAD, 30 classes (main test): Comp-LDCT-GPTQ4 ★ minus each method, I-AUROC

| Method | difference (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SubspaceAD-G | -2.61 | [-3.41, -1.86] | 2/30 | < 0.0001 | LOSS |
| AnomalyDINO-S | -2.21 | [-3.75, -0.71] | 6/30 | 0.0140 | LOSS |
| LocalSubspaceAD-B (re-implemented) | -1.97 | [-3.72, -0.26] | 8/30 | 0.0291 | LOSS |
| PatchCore WRN50 1% | -1.45 | [-3.13, +0.21] | 12/30 | 0.0803 | INCONC |
| PatchCore-Edge | +3.46 | [+1.37, +5.83] | 22/30 | 0.0081 | WIN |
| STFPM-MobileNetV2 | +6.20 | [+4.19, +8.03] | 26/30 | < 0.0001 | WIN |
| PaDiM-Edge | +7.44 | [+5.38, +9.49] | 27/30 | < 0.0001 | WIN |
| PatchCore-Lite (paper formula) | +21.39 | [+18.47, +24.37] | 30/30 | < 0.0001 | WIN |
| PaDiM-Lite | +23.74 | [+21.43, +25.97] | 30/30 | < 0.0001 | WIN |

- Classes are treated as the independent unit: 10,000 bootstrap resamples over classes, two-sided Wilcoxon signed-rank test on per-class differences, and Holm correction across the methods in this table. WIN / LOSS require the 95% CI to exclude 0 and Holm-adjusted p < 0.05; EQUIV requires the 95% CI to lie within ±0.50 pp.

## Real-IAD subset: the 10 classes where ProCon, RAD and ADiT were also evaluated

| Method | AUPRO@5 | AUPRO@30 | Pixel AP | I-AUROC |
| :--- | ---: | ---: | ---: | ---: |
| SubspaceAD-G | 90.56 | 97.63 | 49.36 | 92.30 |
| Comp-LDCT-GPTQ4 ★ | 89.61 | 97.38 | 44.88 | 91.04 |
| ADiT-B † | 87.17 | 96.18 | 53.37 | 92.42 |
| ADiT-S † | 86.81 | 96.13 | 50.15 | 92.29 |
| RAD | 84.92 | 96.18 | 39.33 | 92.46 |
| ProCon | 83.52 | 95.21 | 44.41 | 93.18 |

- Classes: end_cap, eraser, fire_hood, phone_battery, porcelain_doll, rolled_strip_base, sim_card_set, toothbrush, vcpill, zipper. Partial 10-class subset (additional baselines not run on all 30 classes); not averaged with the 30-class table and excluded from statistical testing. † ADiT starts from weights trained on labelled defects.

## Total memory break-even: smallest number of product types (N) where Comp-LDCT-GPTQ4 ★ is smaller

| Method | shared network MiB | per class KiB | smallest N |
| :--- | ---: | ---: | ---: |
| AnomalyDINO-S | 84.1 | 1,867,012.3 | 1 (all N ≥ 1) |
| LocalSubspaceAD-B (re-implemented) | 124.6 | 76,524.4 | 1 (all N ≥ 1) |
| PaDiM-Edge | 2.1 | 2,443.9 | 53 |
| PaDiM-Lite | 2.1 | 85.8 | 5,757 |
| PatchCore WRN50 1% | 95.0 | 74,682.5 | 1 (all N ≥ 1) |
| PatchCore-Edge | 0.9 | 6,250.6 | 21 |
| PatchCore-Lite (paper formula) | 0.9 | 238.1 | 727 |
| STFPM-MobileNetV2 | 0.9 | 972.0 | 140 |
| SubspaceAD-G | 1573.2 | 5,857.2 | 1 (all N ≥ 1) |

- Total = shared network + N × per-class state. Comp-LDCT-GPTQ4 ★ uses a 124.6 MiB shared backbone (DINOv2-B/14) and 64.0 KiB per class.

## MVTec AD, 15 classes (development set, not blind)

| Method | AUPRO@5 | AUPRO@30 | Pixel AP | Pixel AUROC | I-AUROC | shared network MiB | per class KiB | total for 15 classes MiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAD | 85.25 | 96.84 | 71.27 | 98.60 | 99.55 | 326.7 | 2,279,012.0 | 33710.7 |
| ProCon | 84.86 | 96.58 | 71.39 | 98.81 | 99.63 | 330.3 | 189,669.3 | 3108.6 |
| ADiT-B † | 84.31 | 96.11 | 73.72 | 98.54 | 99.15 | 21.0 | 743,400.7 | 10910.6 |
| ADiT-S † | 83.89 | 96.04 | 72.92 | 98.55 | 98.90 | 11.9 | 557,550.5 | 8179.2 |
| SubspaceAD-G | 83.79 | 95.64 | 63.93 | 98.18 | 99.19 | 1573.2 | 5,926.4 | 1660.0 |
| LocalSubspaceAD-B (re-implemented) | 83.69 | 96.68 | 65.29 | 98.64 | 99.40 | 124.6 | 85,454.9 | 1376.4 |
| Comp-INT8 (256 KiB reference) | 83.48 | 95.33 | 63.77 | 98.13 | 98.39 | 124.6 | 250.1 | 128.2 |
| Comp-LDCT-GPTQ4 ★ | 83.36 | 95.32 | 64.47 | 98.18 | 98.35 | 124.6 | 64.0 | 125.5 |
| AnomalyDINO-S | 76.05 | 93.29 | 59.74 | 97.64 | 99.12 | 84.1 | 371,613.9 | 5527.7 |
| STFPM-MobileNetV2 | 71.28 | 91.49 | 56.21 | 96.59 | 92.38 | 0.9 | 972.0 | 15.2 |
| PatchCore WRN50 1% | 68.09 | 92.36 | 56.25 | 97.86 | 98.28 | 95.0 | 14,865.9 | 312.8 |
| PaDiM-Edge | 58.13 | 90.26 | 42.80 | 97.15 | 93.75 | 2.1 | 2,443.9 | 37.9 |
| PatchCore-Edge | 58.13 | 87.97 | 53.78 | 97.40 | 96.09 | 0.9 | 6,250.6 | 92.5 |
| PatchCore-Lite (released code) | 52.70 | 83.11 | 51.22 | 96.37 | 87.96 | 0.9 | 238.1 | 4.4 |
| PatchCore-Lite (paper formula) | 52.60 | 83.08 | 51.37 | 96.36 | 90.18 | 0.9 | 238.1 | 4.4 |
| PaDiM-Lite | 47.51 | 82.23 | 34.23 | 93.74 | 84.18 | 2.1 | 85.8 | 3.4 |

- Ranked by AUPRO@5. † ADiT starts from weights trained on labelled defects.

## MVTec AD, 15 classes (development set, not blind): Comp-LDCT-GPTQ4 ★ minus each method, AUPRO@5

| Method | difference (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: |
| RAD | -1.88 | [-5.16, +0.62] | 8/15 | 1.0000 | INCONC |
| ProCon | -1.50 | [-4.01, +0.66] | 8/15 | 1.0000 | INCONC |
| ADiT-B † | -0.95 | [-5.03, +2.30] | 8/15 | 1.0000 | INCONC |
| ADiT-S † | -0.53 | [-4.67, +2.97] | 9/15 | 1.0000 | INCONC |
| SubspaceAD-G | -0.43 | [-1.85, +0.89] | 7/15 | 1.0000 | INCONC |
| LocalSubspaceAD-B (re-implemented) | -0.33 | [-2.93, +2.25] | 8/15 | 1.0000 | INCONC |
| AnomalyDINO-S | +7.31 | [+4.56, +10.35] | 14/15 | 0.0022 | WIN |
| STFPM-MobileNetV2 | +12.08 | [+7.51, +16.76] | 12/15 | 0.0077 | WIN |
| PatchCore WRN50 1% | +15.28 | [+8.94, +21.30] | 14/15 | 0.0081 | WIN |
| PaDiM-Edge | +25.23 | [+17.85, +32.63] | 14/15 | 0.0016 | WIN |
| PatchCore-Edge | +25.24 | [+15.55, +34.45] | 14/15 | 0.0077 | WIN |
| PatchCore-Lite (released code) | +30.67 | [+20.51, +40.06] | 14/15 | 0.0022 | WIN |
| PatchCore-Lite (paper formula) | +30.76 | [+20.71, +40.07] | 14/15 | 0.0022 | WIN |
| PaDiM-Lite | +35.85 | [+26.97, +44.67] | 15/15 | 0.0009 | WIN |

- Classes are treated as the independent unit: 10,000 bootstrap resamples over classes, two-sided Wilcoxon signed-rank test on per-class differences, and Holm correction across the methods in this table. WIN / LOSS require the 95% CI to exclude 0 and Holm-adjusted p < 0.05; EQUIV requires the 95% CI to lie within ±0.50 pp.

## MVTec AD, 15 classes (development set, not blind): Comp-LDCT-GPTQ4 ★ minus each method, I-AUROC

| Method | difference (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ProCon | -1.28 | [-2.76, -0.20] | 2/15 | 0.4049 | INCONC |
| RAD | -1.20 | [-2.69, -0.09] | 2/15 | 0.4122 | INCONC |
| LocalSubspaceAD-B (re-implemented) | -1.05 | [-2.48, +0.08] | 2/15 | 0.6932 | INCONC |
| SubspaceAD-G | -0.84 | [-2.10, -0.10] | 2/15 | 0.3434 | INCONC |
| ADiT-B † | -0.80 | [-1.77, -0.01] | 4/15 | 0.6932 | INCONC |
| AnomalyDINO-S | -0.77 | [-1.80, +0.03] | 4/15 | 0.7234 | INCONC |
| ADiT-S † | -0.55 | [-1.48, +0.24] | 4/15 | 0.7234 | INCONC |
| PatchCore WRN50 1% | +0.07 | [-1.78, +1.88] | 6/15 | 0.9292 | INCONC |
| PatchCore-Edge | +2.26 | [-0.03, +4.99] | 11/15 | 0.4049 | INCONC |
| PaDiM-Edge | +4.60 | [+1.54, +8.76] | 12/15 | 0.0429 | WIN |
| STFPM-MobileNetV2 | +5.97 | [+2.51, +10.51] | 12/15 | 0.0244 | WIN |
| PatchCore-Lite (paper formula) | +8.17 | [+4.06, +12.42] | 13/15 | 0.0242 | WIN |
| PatchCore-Lite (released code) | +10.39 | [+5.71, +15.43] | 14/15 | 0.0026 | WIN |
| PaDiM-Lite | +14.17 | [+7.31, +22.20] | 13/15 | 0.0159 | WIN |

- Classes are treated as the independent unit: 10,000 bootstrap resamples over classes, two-sided Wilcoxon signed-rank test on per-class differences, and Holm correction across the methods in this table. WIN / LOSS require the 95% CI to exclude 0 and Holm-adjusted p < 0.05; EQUIV requires the 95% CI to lie within ±0.50 pp.

## VisA, 12 classes (development set, not blind)

| Method | AUPRO@5 | AUPRO@30 | Pixel AP | Pixel AUROC | I-AUROC | shared network MiB | per class KiB | total for 12 classes MiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SubspaceAD-G | 87.18 | 96.99 | 49.73 | 99.11 | 98.21 | 1573.2 | 5,758.0 | 1640.6 |
| LocalSubspaceAD-B (re-implemented) | 87.00 | 97.23 | 45.89 | 99.19 | 97.99 | 124.6 | 89,770.1 | 1176.6 |
| Comp-INT8 (256 KiB reference) | 86.48 | 96.86 | 45.93 | 98.98 | 96.38 | 124.6 | 254.8 | 127.6 |
| Comp-LDCT-GPTQ4 ★ | 85.43 | 96.57 | 45.92 | 98.95 | 96.28 | 124.6 | 64.0 | 125.3 |
| ADiT-B † | 80.99 | 94.50 | 53.19 | 99.16 | 95.65 | 21.0 | 2,217,245.2 | 26004.3 |
| ADiT-S † | 80.83 | 94.86 | 51.57 | 99.16 | 95.78 | 11.9 | 1,662,933.9 | 19499.4 |
| ProCon | 80.51 | 94.58 | 50.12 | 99.19 | 98.70 | 330.3 | 565,716.7 | 6959.8 |
| RAD | 79.38 | 95.10 | 47.57 | 99.20 | 96.16 | 326.7 | 6,797,315.0 | 79982.7 |
| AnomalyDINO-S | 74.54 | 90.46 | 41.89 | 98.40 | 94.83 | 84.1 | 1,108,356.3 | 13072.7 |
| STFPM-MobileNetV2 | 61.95 | 85.59 | 29.53 | 96.69 | 90.30 | 0.9 | 972.0 | 12.3 |
| PatchCore WRN50 1% | 57.03 | 84.61 | 38.83 | 97.60 | 91.36 | 95.0 | 44,336.8 | 614.6 |
| PatchCore-Edge | 49.26 | 81.35 | 32.79 | 96.96 | 89.09 | 0.9 | 6,250.6 | 74.2 |
| PatchCore-Lite (paper formula) | 40.79 | 71.18 | 29.38 | 94.33 | 84.07 | 0.9 | 238.1 | 3.7 |
| PatchCore-Lite (released code) | 39.17 | 70.04 | 29.10 | 94.16 | 77.73 | 0.9 | 238.1 | 3.7 |
| PaDiM-Edge | 37.70 | 76.16 | 24.43 | 96.44 | 84.01 | 2.1 | 2,443.9 | 30.8 |
| PaDiM-Lite | 23.40 | 60.89 | 14.69 | 92.03 | 74.44 | 2.1 | 85.8 | 3.1 |

- Ranked by AUPRO@5. † ADiT starts from weights trained on labelled defects.

## VisA, 12 classes (development set, not blind): Comp-LDCT-GPTQ4 ★ minus each method, AUPRO@5

| Method | difference (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SubspaceAD-G | -1.75 | [-3.43, -0.20] | 2/12 | 0.0684 | INCONC |
| LocalSubspaceAD-B (re-implemented) | -1.56 | [-3.15, -0.03] | 3/12 | 0.1294 | INCONC |
| ADiT-B † | +4.44 | [+2.04, +6.81] | 11/12 | 0.0366 | WIN |
| ADiT-S † | +4.61 | [+2.15, +7.06] | 11/12 | 0.0273 | WIN |
| ProCon | +4.92 | [+2.56, +7.25] | 11/12 | 0.0122 | WIN |
| RAD | +6.05 | [+3.55, +9.49] | 11/12 | 0.0068 | WIN |
| AnomalyDINO-S | +10.89 | [+8.08, +14.00] | 12/12 | 0.0068 | WIN |
| STFPM-MobileNetV2 | +23.48 | [+17.39, +30.85] | 12/12 | 0.0068 | WIN |
| PatchCore WRN50 1% | +28.41 | [+22.23, +34.68] | 12/12 | 0.0068 | WIN |
| PatchCore-Edge | +36.17 | [+29.29, +42.87] | 12/12 | 0.0068 | WIN |
| PatchCore-Lite (paper formula) | +44.64 | [+36.16, +53.08] | 12/12 | 0.0068 | WIN |
| PatchCore-Lite (released code) | +46.26 | [+37.27, +55.35] | 12/12 | 0.0068 | WIN |
| PaDiM-Edge | +47.73 | [+37.78, +57.90] | 12/12 | 0.0068 | WIN |
| PaDiM-Lite | +62.04 | [+51.62, +71.87] | 12/12 | 0.0068 | WIN |

- Classes are treated as the independent unit: 10,000 bootstrap resamples over classes, two-sided Wilcoxon signed-rank test on per-class differences, and Holm correction across the methods in this table. WIN / LOSS require the 95% CI to exclude 0 and Holm-adjusted p < 0.05; EQUIV requires the 95% CI to lie within ±0.50 pp.

## VisA, 12 classes (development set, not blind): Comp-LDCT-GPTQ4 ★ minus each method, I-AUROC

| Method | difference (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ProCon | -2.42 | [-3.81, -1.17] | 1/12 | 0.0078 | LOSS |
| SubspaceAD-G | -1.93 | [-3.15, -0.90] | 0/12 | 0.0068 | LOSS |
| LocalSubspaceAD-B (re-implemented) | -1.71 | [-2.94, -0.64] | 1/12 | 0.0293 | LOSS |
| RAD | +0.12 | [-1.48, +1.94] | 4/12 | 1.0000 | INCONC |
| ADiT-S † | +0.50 | [-0.92, +2.06] | 7/12 | 1.0000 | INCONC |
| ADiT-B † | +0.63 | [-0.73, +1.98] | 6/12 | 1.0000 | INCONC |
| AnomalyDINO-S | +1.46 | [-0.46, +3.71] | 9/12 | 0.9336 | INCONC |
| PatchCore WRN50 1% | +4.92 | [+1.29, +9.16] | 9/12 | 0.1709 | INCONC |
| STFPM-MobileNetV2 | +5.98 | [+3.30, +9.57] | 12/12 | 0.0068 | WIN |
| PatchCore-Edge | +7.19 | [+2.73, +12.64] | 10/12 | 0.0239 | WIN |
| PatchCore-Lite (paper formula) | +12.21 | [+7.20, +17.68] | 12/12 | 0.0068 | WIN |
| PaDiM-Edge | +12.27 | [+7.69, +17.42] | 12/12 | 0.0068 | WIN |
| PatchCore-Lite (released code) | +18.55 | [+14.26, +23.30] | 12/12 | 0.0068 | WIN |
| PaDiM-Lite | +21.84 | [+16.00, +27.73] | 12/12 | 0.0068 | WIN |

- Classes are treated as the independent unit: 10,000 bootstrap resamples over classes, two-sided Wilcoxon signed-rank test on per-class differences, and Holm correction across the methods in this table. WIN / LOSS require the 95% CI to exclude 0 and Holm-adjusted p < 0.05; EQUIV requires the 95% CI to lie within ±0.50 pp.

## Ablation of the 64 KiB INT4 bank (MVTec AD + VisA, 27 classes, plain class mean)

| Configuration | what it tests | KiB | AUPRO@5 | difference (pp) | 95% bootstrap CI | p (Wilcoxon, Holm) | I-AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ (64 KiB, ref) | reference | 64.0 | 84.28 | reference |  |  | 97.43 |
| Comp-LDCT-RTN4 (64 KiB) | plain rounding (no GPTQ) | 64.0 | 83.62 | -0.66 | [-1.21, -0.19] | 0.1196 | 97.43 |
| Comp-GPTQ4 (64 KiB) | no DCT rotation, GPTQ kept | 64.0 | 83.35 | -0.93 | [-1.84, -0.16] | 0.1229 | 96.90 |
| Comp-RTN4 (64 KiB) | raw INT4 (no rotation, no GPTQ) | 64.0 | 78.28 | -6.00 | [-8.94, -3.35] | 0.0004 | 95.90 |
| PCA-LDCT-GPTQ4 (64 KiB) | always store principal (PCA) subspace | 64.0 | 81.90 | -2.38 | [-4.16, -0.68] | 0.0480 | 95.42 |
| Comp-LDCT-GPTQ4 (fixed complement) | always store complement subspace | 64.0 | 84.28 | +0.00 | [+0.00, +0.00] | 1.0000 | 97.43 |
| Comp-LDCT-GPTQ4 [392 px only] | single 392-px scale, same budget | 62.8 | 80.41 | -3.87 | [-4.62, -3.14] | < 0.0001 | 97.25 |
| Comp-LDCT-GPTQ4 [784 px only] | single 784-px scale, same budget | 63.6 | 84.74 | +0.46 | [-0.28, +1.23] | 0.2963 | 97.12 |
| Comp-LDCT-GPTQ4 @ 16 KiB | 16 KiB budget | 15.7 | 78.40 | -5.89 | [-7.36, -4.49] | < 0.0001 | 95.63 |
| Comp-LDCT-GPTQ4 @ 32 KiB | 32 KiB budget | 31.5 | 82.53 | -1.76 | [-2.50, -1.07] | 0.0003 | 97.00 |
| Comp-LDCT-GPTQ4 @ 128 KiB | 128 KiB budget | 126.3 | 84.80 | +0.52 | [+0.18, +0.92] | 0.0452 | 97.46 |
| Comp-LDCT-GPTQ4 @ full rank | unbudgeted (full complement rank) | 158.9 | 84.91 | +0.63 | [+0.23, +1.11] | 0.0452 | 97.44 |
| PCA-FP16 @ full rank | uncompressed detector | 1,690.0 | 84.93 | +0.64 | [+0.24, +1.13] | 0.0452 | 97.49 |
| Comp-INT8 @ 256 KiB | INT8 codec at 256 KiB | 252.2 | 84.81 | +0.53 | [+0.19, +0.92] | 0.0452 | 97.50 |

- Difference = configuration minus the reference over the 27 classes. Run by the same harness with 100% of the official training images and full-frame resizing, so the numbers differ slightly from the Stage 0-9 tables.
- Fixed complement equals the adaptive reference on every class: on DINOv2 blocks 5-8 the adaptive rule selects the complement subspace in 27/27 classes.

## Real-IAD 8-class subset: same-feature compression baselines at 64 KiB (DINOv2-B/14, 392+784)

| Method | per class KiB | AUPRO@5 | AUPRO@30 | Pixel AP | I-AUROC | ours minus method (pp) | 95% bootstrap CI | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA-FP16 (full rank) | 1,675.7 | 90.62 | 97.90 | 40.06 | 86.35 | -1.09 | [-1.63, -0.64] | 0.0312 | LOSS |
| Comp-LDCT-GPTQ4 ★ | 64.0 | 89.53 | 97.61 | 36.37 | 86.27 | reference |  |  |  |
| RP-PCA-Tight-FP16 | 63.5 | 89.18 | 97.45 | 41.18 | 84.89 | +0.34 | [-0.75, +1.61] | 0.8438 | INCONC |
| PCA-LDCT-GPTQ4 | 64.0 | 86.94 | 96.85 | 37.75 | 78.93 | +2.59 | [+0.43, +5.35] | 0.1562 | INCONC |
| Coreset-PQ16-1NN | 64.0 | 53.39 | 78.33 | 11.84 | 65.09 | +36.14 | [+21.19, +53.10] | 0.0312 | WIN |

- Classes: button_battery, mint, pcb, plastic_plug, tape, terminalblock, usb_adaptor, wooden_beads. Identical two-scale DINOv2-B/14 (392+784, blocks 5-8) features on Tesla T4; ours parity against `sota_lowmem_per_class.csv` is within 0.0002 pp across all 8 classes.
- Comp-LDCT-GPTQ4 ★ @ 64 KiB beats Coreset-PQ16-1NN (+36.14 pp, WIN), leads PCA-LDCT-GPTQ4 by +2.59 pp (95% CI [+0.43, +5.35], Holm p = 0.1562 -> INCONC on N = 8 classes) and RP-PCA-Tight-FP16 by +0.34 pp AUPRO@5 / +1.38 pp I-AUROC (INCONC), while staying within 1.09 pp of uncompressed PCA-FP16 (1,675.7 KiB).

## Real-IAD 8-class subset: 3-seed stability of stochastic baselines (seeds 0, 1, 2)

| Method | AUPRO@5 (seed 0) | AUPRO@5 (3-seed mean ± SD) | I-AUROC (seed 0) | I-AUROC (3-seed mean ± SD) |
| :--- | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ (deterministic ref) | 89.53 | 89.53 ± 0.00 | 86.27 | 86.27 ± 0.00 |
| LocalSubspaceAD-B (re-implemented) | 86.85 | 86.17 ± 1.19 | 88.96 | 88.85 ± 0.64 |
| PatchCore WRN50 1% | 66.42 | 66.56 ± 0.13 | 88.05 | 88.10 ± 0.06 |
| STFPM-MobileNetV2 | 62.36 | 62.31 ± 0.08 | 81.41 | 81.64 ± 0.47 |
| PatchCore-Edge | 51.83 | 51.83 ± 0.00 | 83.07 | 83.07 ± 0.00 |
| PaDiM-Edge | 39.22 | 39.39 ± 0.18 | 79.87 | 79.94 ± 0.08 |
| PatchCore-Lite (paper formula) | 29.96 | 29.96 ± 0.00 | 62.91 | 62.91 ± 0.00 |
| PaDiM-Lite | 17.15 | 16.90 ± 0.25 | 64.72 | 65.03 ± 0.32 |

- Classes: button_battery, mint, pcb, plastic_plug, tape, terminalblock, usb_adaptor, wooden_beads. Mean and sample SD (ddof = 1) of the 8-class macro across seeds 0, 1 and 2 (seed 0 from the main 30-class run; seeds 1 and 2 plus all 3 seeds of LocalSubspaceAD-B from the Tesla T4 follow-up run).
- Seed variance is minimal across all external baselines (AUPRO@5 SD <= 0.25 pp; PatchCore-Edge and PatchCore-Lite are deterministic across seeds), and LocalSubspaceAD-B averages 86.17 ± 1.19 AUPRO@5, confirming the seed-0 conclusions.

## Notes

- STFPM-MobileNetV2 was re-run across all 57 classes with the official code settings (weight decay 1e-4, epoch selected on a 20% validation split of the normal training images) after part of the Real-IAD results had been observed; the initial run used anomalib's weight decay (1e-3) and the final epoch. On MVTec AD the re-run achieves 92.38 I-AUROC vs. 89.6 published for the same layers (PaSTe), so it does not understate STFPM.
- 38 of the 802 runs executed on an NVIDIA L4 rather than a Tesla T4, so harness runtimes are not compared directly; controlled single-device Tesla T4 latency and peak VRAM measurements are reported in [latency_vram_same_gpu.md](latency_vram_same_gpu.md).
- Published Real-IAD numbers for Dinomaly, INP-Former, EfficientAD-M, ProCon, RAD and ADiT use different preprocessing and evaluation settings and are not repeated here.
- Main 30-class table uses seed 0; 3-seed verification (seeds 0, 1, 2) was completed on the 8-class Real-IAD subset above (external baseline SD <= 0.25 pp AUPRO@5; LocalSubspaceAD-B 86.17 ± 1.19), confirming all seed-0 rankings.
