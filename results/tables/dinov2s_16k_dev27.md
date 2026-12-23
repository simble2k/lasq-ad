# Dev-27 DINOv2-S/14 16 KiB and full-complement follow-up (100% train)

Post-hoc Dev-27 100%-train full-frame (256x256, Tesla T4x2, PyTorch 2.11.0+cu130, Python 3.13.16, 12.6 min) DINOv2-S/14 (392+784 px, blocks 5-8, D = 384) follow-up completing the 16 KiB and full-complement comparison on MVTec AD (15 classes) and VisA (12 classes).

Sources: `data/benchmark_100pct/dinov2s_16k_dev27_per_class.csv` (6 arms x 27 classes = 162 rows) and `data/benchmark_100pct/dinov2s_16k_dev27_summary.json`; runner: `experiments/run_dinov2s_16k_dev27.py`.

## 1. Dev-27 macro means (50/50 MVTec AD + VisA, DINOv2-S/14)

| Method | KiB | Cols (392/784) | MVTec AUPRO@5 | VisA AUPRO@5 | Dev-27 AUPRO@5 | Pixel AP | I-AUROC | Ratio | Enc (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA-FP16 (uncompressed, D=384) | 441.0 | 297/288 | 81.97 | 83.50 | 82.74 | 51.58 | 96.43 | 1.00x | 29.0 |
| Comp-LDCT-GPTQ4 ★ (full comp., <=64 KiB) | 36.8 | 87/96 | 81.94 | 83.31 | 82.62 | 51.58 | 96.38 | 1.06x | 192.9 |
| PCA-LDCT-GPTQ4 (64 KiB) | 63.9 | 163/163 | 81.22 | 82.49 | 81.85 | 50.21 | 96.23 | 1.50x | 213.4 |
| Comp-LDCT-GPTQ4 ★ (16 KiB) | 15.8 | 36/36 | 80.51 | 81.42 | 80.97 | 49.80 | 96.09 | 1.09x | 164.2 |
| Comp-LDCT-RTN4 peak (16 KiB) | 15.8 | 36/36 | 79.60 | 81.26 | 80.43 | 49.14 | 95.90 | 1.54x | 17.8 |
| Comp-FP32 oracle (16 KiB cols) | 109.5 | 36/36 | 80.47 | 81.94 | 81.20 | 49.84 | 96.22 | 1.00x | 0.9 |

- At full complement rank (36.8 KiB, 12.0x smaller than PCA-FP16 at 441.0 KiB), Comp-LDCT-GPTQ4 ★ reaches 82.62 AUPRO@5 (-0.11 pp class-mean delta vs. PCA-FP16 at 82.74, EQUIV) with identical 51.58 Pixel AP.
- At 16 KiB (15.8 KiB, 36 cols/scale), Comp-LDCT-GPTQ4 ★ reaches 80.97 AUPRO@5 vs. 80.43 for peak RTN4 (+0.58 pp across 27 classes, 19/27 won, raw p = 0.0362, Holm p = 0.1086, INCONC) and matches its 16 KiB FP32 oracle at 81.20 (-0.21 pp, EQUIV).

## 2. Parity check vs. locked Dev-27 DINOv2-S (`benchmark_100pct_cross_backbone.csv`)

| Arm | Observed | Expected | Delta (pp) |
| :--- | ---: | ---: | ---: |
| s14_pca_fp16 | 82.74 | 82.66 | +0.077 |
| s14_lasq_full | 82.62 | 82.58 | +0.041 |

- Both reference arms reproduce the locked Drive DINOv2-S/14 run within <= 0.08 pp.

## 3. Paired class-level Wilcoxon + Holm + 10k bootstrap contrasts (27 classes, +/-0.50 pp margin)

| Contrast | Delta (pp) | 95% bootstrap CI | classes won | p (raw) | p (Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| s14_lasq_full_minus_pca_fp16 | -0.11 | [-0.21, -0.00] | 11/27 | 0.0906 | 0.1811 | EQUIV |
| s14_lasq_16k_minus_rtn4_peak_16k | +0.58 | [+0.14, +1.04] | 19/27 | 0.0362 | 0.1086 | INCONC |
| s14_lasq_16k_minus_oracle_16k | -0.21 | [-0.43, -0.00] | 10/27 | 0.1056 | 0.1811 | EQUIV |
| s14_lasq_full_minus_lasq_16k | +1.63 | [+1.10, +2.17] | 25/27 | < 0.0001 | < 0.0001 | WIN |

- Class-level paired bootstrap (10,000 resamples) + two-sided Wilcoxon signed-rank test with Holm correction across the 4 contrasts.
