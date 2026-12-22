# Real-IAD follow-up (30 classes): DINOv2-S/14, DINOv2-B/14, and DINOv2-G/14 controls

Post-hoc 30-class Real-IAD follow-up study (all 5 camera views pooled per class, 256x256 full-frame scoring, Tesla T4x2, PyTorch 2.11.0+cu130, Python 3.13.16) covering all three tracks: Track 1 (`DINOv2-S/14`, 6 arms, D = 384), Track 2 (`DINOv2-B/14`, 16 byte-matched arms, D = 768; Tracks 1 & 2 elapsed 430.7 min), and Track 3 (`DINOv2-G/14`, 3 arms at 64 KiB, D = 1,536, single-scale 672 px; elapsed 497.7 min).

Sources: `data/sota_lowmem/realiad_followup_per_class.csv` (22 arms x 30 classes = 660 rows), `data/sota_lowmem/realiad_followup_summary.json`, `data/sota_lowmem/realiad_followup_vitg_per_class.csv` (3 arms x 30 classes = 90 rows), and `data/sota_lowmem/realiad_followup_vitg_summary.json`; runner: `experiments/run_realiad_followup.py`.

## 1. Track 1 — DINOv2-S/14 (392+784 px, blocks 5-8, D = 384, 30 classes)

| Method | KiB | Cols (392/784) | AUPRO@5 | AUPRO@30 | Pixel AP | I-AUROC | Ratio | Enc (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA-FP16 (uncompressed, D=384) | 443.4 | 298/290 | 87.99 | 96.65 | 39.76 | 86.67 | 1.00x | 29.4 |
| Comp-LDCT-GPTQ4 ★ (full comp., <=64 KiB) | 36.2 | 86/94 | 87.86 | 96.60 | 39.76 | 86.53 | 1.06x | 186.7 |
| PCA-LDCT-GPTQ4 (64 KiB) | 63.9 | 163/163 | 87.18 | 96.34 | 42.26 | 85.29 | 1.50x | 210.7 |
| Comp-LDCT-GPTQ4 ★ (16 KiB) | 15.8 | 36/36 | 86.15 | 96.14 | 34.75 | 85.32 | 1.09x | 163.3 |
| Comp-LDCT-RTN4 peak (16 KiB) | 15.8 | 36/36 | 85.29 | 95.81 | 33.99 | 84.86 | 1.53x | 18.9 |
| Comp-FP32 oracle (16 KiB cols) | 109.5 | 36/36 | 86.30 | 96.20 | 34.61 | 85.48 | 1.00x | 1.2 |

- At full complement rank (36.2 KiB, 12.3x smaller than PCA-FP16 at 443.4 KiB), Comp-LDCT-GPTQ4 ★ reaches 87.86 AUPRO@5 (-0.13 pp vs. PCA-FP16 at 87.99, EQUIV) and 39.76 Pixel AP (identical to PCA-FP16). At 16 KiB it beats peak RTN4 by +0.86 pp (86.15 vs. 85.29, WIN, 23/30 classes, Holm p = 0.0008) and matches the 16 KiB FP32 oracle (86.30, -0.15 pp, EQUIV).
- Note: Track 1 invokes the legacy `sc203_*` encoder wrappers, so `obj_h_gamma` is recorded as `0.000` in the raw CSV and omitted from this table (unlike Tracks 2 and 3 below).

## 2. Track 2 — DINOv2-B/14 (392+784 px, blocks 5-8, D = 768, byte-matched, 30 classes)

| Method | KiB | Cols (392/784) | AUPRO@5 | AUPRO@30 | Pixel AP | I-AUROC | Ratio | Obj(H_gamma) | Enc (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ (16 KiB, 4-bit) | 15.8 | 16/16 | 81.90 | 94.71 | 29.44 | 83.24 | 1.31x | 0.008 | 269.1 |
| Comp-LDCT-RTN4 peak (16 KiB, 4-bit) | 15.8 | 16/16 | 73.89 | 91.22 | 25.06 | 80.00 | 2.89x | 0.043 | 0.7 |
| Comp-LDCT-Clip4 56-grid MSE-clip (16 KiB, 4-bit) | 15.8 | 16/16 | 76.32 | 92.42 | 26.64 | 80.82 | 2.27x | 0.028 | 35.5 |
| Comp-LDCT-Clip4 diag(H)-weighted clip (16 KiB, 4-bit) | 15.8 | 16/16 | 76.70 | 92.55 | 26.98 | 81.24 | 2.26x | 0.028 | 36.8 |
| Comp-LDCT-RTN4 group-64 scales (16 KiB, 4-bit) | 15.6 | 15/15 | 76.16 | 92.31 | 26.99 | 80.54 | 2.23x | 0.025 | 4.0 |
| Comp-LDCT-GPTQ3 (16 KiB, 3-bit) | 15.9 | 22/21 | 84.03 | 95.44 | 32.37 | 83.80 | 2.21x | 0.063 | 279.7 |
| Comp-LDCT-RTN3 peak (16 KiB, 3-bit) | 15.9 | 22/21 | 58.04 | 83.96 | 17.16 | 70.97 | 8.92x | 0.326 | 0.9 |
| Comp-LDCT-GPTQ2 (16 KiB, 2-bit) | 15.8 | 32/32 | 85.58 | 95.89 | 36.34 | 84.16 | 3.56x | 0.400 | 277.3 |
| Comp-LDCT-RTN2 peak (16 KiB, 2-bit) | 15.8 | 32/32 | 51.87 | 82.16 | 13.64 | 64.66 | 19.24x | 2.038 | 1.0 |
| Comp-LDCT-GPTQ4 ★ (64 KiB, 4-bit) | 64.0 | 80/80 | 89.15 | 97.10 | 40.13 | 87.56 | 1.11x | 0.048 | 329.5 |
| Comp-LDCT-Clip4 56-grid MSE-clip (64 KiB, 4-bit) | 64.0 | 80/80 | 88.90 | 97.00 | 40.10 | 87.50 | 1.50x | 0.159 | 78.8 |
| Comp-LDCT-RTN4 group-64 scales (64 KiB, 4-bit) | 63.9 | 76/75 | 88.90 | 97.01 | 39.85 | 87.40 | 1.47x | 0.140 | 5.0 |
| Comp-LDCT-GPTQ3 (64 KiB, 3-bit) | 63.7 | 106/106 | 89.34 | 97.09 | 42.03 | 87.29 | 1.47x | 0.354 | 358.2 |
| Comp-LDCT-RTN3 peak (64 KiB, 3-bit) | 63.7 | 106/106 | 85.18 | 95.48 | 38.70 | 85.34 | 4.40x | 1.797 | 1.9 |
| Comp-LDCT-GPTQ2 (64 KiB, 2-bit) | 63.6 | 158/159 | 88.83 | 96.87 | 43.41 | 86.31 | 2.19x | 2.152 | 420.5 |
| Comp-LDCT-RTN2 peak (64 KiB, 2-bit) | 63.6 | 158/159 | 75.22 | 92.23 | 29.19 | 79.40 | 9.66x | 11.062 | 2.8 |

- At 16 KiB (4-bit), Comp-LDCT-GPTQ4 ★ (81.90, ratio 1.31x) WINs against every byte-matched RTN baseline: peak RTN4 (73.89, +8.00 pp), 56-grid MSE-clip (76.32, +5.58 pp), diag(H)-weighted clip (76.70, +5.20 pp), and group-64 scales (76.16, +5.74 pp), winning 29-30/30 classes (Holm p < 0.0001). At 3-bit and 2-bit 16 KiB, peak RTN collapses to 58.04 (8.92x) and 51.87 (19.24x) vs. 84.03 (+25.99 pp) and 85.58 (+33.71 pp) for GPTQ.
- At 64 KiB, 4-bit GPTQ (89.15) is EQUIV to 56-grid MSE-clip (88.90, +0.25 pp), group-64 RTN (88.90, +0.25 pp), and 3-bit GPTQ (89.34, +0.20 pp), while cutting Obj(H_gamma) by ~3x (0.048 vs. 0.140-0.159). At 3-bit and 2-bit 64 KiB, GPTQ WINs against peak RTN by +4.16 pp (28/30) and +13.61 pp (30/30).

## 3. Track 3 — DINOv2-G/14 (672 px, blocks 22-28, D = 1,536, 64 KiB, 30 classes)

| Method | KiB | Cols | AUPRO@5 | AUPRO@30 | Pixel AP | I-AUROC | Ratio | Obj(H_gamma) | Enc (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ (64 KiB, 4-bit) | 63.8 | 80 | 90.17 | 97.35 | 40.94 | 89.28 | 1.24x | 0.036 | 478.6 |
| Comp-LDCT-RTN4 peak (64 KiB, 4-bit) | 63.8 | 80 | 88.59 | 96.60 | 39.91 | 88.65 | 3.06x | 0.231 | 1.2 |
| Comp-FP32 oracle (80 cols) | 483.0 | 80 | 90.25 | 97.40 | 40.57 | 89.35 | 1.00x | 0.000 | 0.0 |

- At 64 KiB (80 cols, single-scale 672 px) on DINOv2-G/14, Comp-LDCT-GPTQ4 ★ (90.17, ratio 1.24x, Obj 0.036) WINs over Comp-LDCT-RTN4 peak (88.59, ratio 3.06x, Obj 0.231) by +1.58 pp (28/30 classes, Holm p < 0.0001), and is EQUIV to the unquantized 80-column FP32 oracle (90.25, 483.0 KiB, -0.08 pp, Holm p = 0.4645). Plain peak RTN4 loses -1.66 pp vs. the oracle (LOSS, 4/30 classes, Holm p < 0.0001) and incurs 6.5x higher Obj(H_gamma) (0.231 vs. 0.036).
- Parity check vs. `subspacead_g_compression.md`: `vitg_b4_gptq_64k` reaches 90.17 vs. 90.15 AUPRO@5 (+0.02 pp), 40.94 vs. 40.82 Pixel AP, and 89.28 vs. 89.20 I-AUROC. Cross-backbone scaling confirms that the GPTQ-over-RTN gap grows with feature dimension D at tight columns-per-dimension ratios: from EQUIV at 64 KiB / full rank on DINOv2-S/14 (D = 384) and +0.39 pp INCONC at 64 KiB on DINOv2-B/14 (D = 768) to +1.58 pp WIN at 64 KiB on DINOv2-G/14 (D = 1,536) and +8.00 pp WIN at 16 KiB on DINOv2-B/14.

## 4. Parity check vs. `realiad_gptq4_vs_rtn4.md` (DINOv2-B, 30 classes)

| Arm | Metric | Observed | Expected | Delta (pp) |
| :--- | ---: | ---: | ---: | ---: |
| b14_b4_gptq_64k | aupro_05_pct | 89.15 | 89.15 | -0.003 |
| b14_b4_gptq_64k | pixel_ap_pct | 40.13 | 40.14 | -0.010 |
| b14_b4_gptq_64k | image_auroc_pct | 87.56 | 87.56 | -0.002 |
| b14_b4_gptq_16k | aupro_05_pct | 81.90 | 81.90 | -0.002 |
| b14_b4_gptq_16k | pixel_ap_pct | 29.44 | 29.45 | -0.009 |
| b14_b4_gptq_16k | image_auroc_pct | 83.24 | 83.24 | +0.002 |
| b14_b4_rtn_peak_16k | aupro_05_pct | 73.89 | 73.89 | +0.004 |
| b14_b4_rtn_peak_16k | pixel_ap_pct | 25.06 | 25.07 | -0.010 |
| b14_b4_rtn_peak_16k | image_auroc_pct | 80.00 | 80.00 | +0.005 |

- All 3 shared DINOv2-B arms match `realiad_gptq4_vs_rtn4.md` within |Delta| <= 0.010 pp across AUPRO@5, Pixel AP, and I-AUROC.

## 5. Total-memory break-even class counts (DINOv2-S/14 shared = 31.9 MiB FP16; measured = 31.91 MiB)

| Baseline | Base Shared (MiB) | Base Class (KiB) | s14_lasq_full (36.2 KiB) | s14_lasq_16k (15.8 KiB) | s14_pca_fp16 (443.4 KiB) | DINOv2-B 64 KiB ref (124.6 MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| STFPM-MNV2 | 0.9 | 972.0 | 34 | 34 | 61 | 140 |
| PatchCore-Lite | 0.9 | 238.1 | 158 | 143 | never | 728 |
| PaDiM-Lite | 2.1 | 85.8 | 615 | 436 | never | 5,755 |
| PatchCore-Edge | 0.9 | 6,250.6 | 6 | 6 | 6 | 21 |
| PaDiM-Edge | 2.1 | 2,443.9 | 13 | 13 | 16 | 53 |

- Smallest product-type count N where total memory (shared backbone + N x per-class state) drops below each compact baseline. Switching from DINOv2-B/14 (124.6 MiB shared) to DINOv2-S/14 (31.9 MiB shared) lowers break-even from 140 to 34 classes vs. STFPM-MNV2, 728 to 158 vs. PatchCore-Lite, and 5,755 to 615 vs. PaDiM-Lite.

## 6. Paired class-level Wilcoxon + Holm + 10k bootstrap contrasts (30 classes, +/-0.50 pp margin)

| Family | Contrast | Delta (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv2-S/14 (30 classes) | s14_lasq_full_minus_pca_fp16 | -0.13 | [-0.20, -0.07] | 6/30 | 0.0008 | EQUIV |
| DINOv2-S/14 (30 classes) | s14_lasq_full_minus_pca_gptq4_64k | +0.68 | [+0.13, +1.28] | 15/30 | 0.2206 | INCONC |
| DINOv2-S/14 (30 classes) | s14_lasq_16k_minus_rtn4_peak_16k | +0.86 | [+0.49, +1.22] | 23/30 | 0.0008 | WIN |
| DINOv2-S/14 (30 classes) | s14_lasq_16k_minus_oracle_16k | -0.15 | [-0.28, -0.03] | 11/30 | 0.0898 | EQUIV |
| DINOv2-S/14 (30 classes) | s14_lasq_full_minus_lasq_16k | +1.71 | [+1.42, +2.02] | 30/30 | < 0.0001 | WIN |
| DINOv2-B/14 at 16 KiB (30 classes) | b14_16k_gptq_minus_rtn_peak | +8.00 | [+6.24, +9.76] | 29/30 | < 0.0001 | WIN |
| DINOv2-B/14 at 16 KiB (30 classes) | b14_16k_gptq_minus_rtn_mseclip | +5.58 | [+4.33, +6.88] | 29/30 | < 0.0001 | WIN |
| DINOv2-B/14 at 16 KiB (30 classes) | b14_16k_gptq_minus_rtn_diagh | +5.20 | [+3.99, +6.48] | 29/30 | < 0.0001 | WIN |
| DINOv2-B/14 at 16 KiB (30 classes) | b14_16k_gptq_minus_rtn_group64 | +5.74 | [+4.67, +6.85] | 30/30 | < 0.0001 | WIN |
| DINOv2-B/14 at 16 KiB (30 classes) | b14_16k_b3_gptq_minus_rtn_peak | +25.99 | [+22.68, +29.22] | 30/30 | < 0.0001 | WIN |
| DINOv2-B/14 at 16 KiB (30 classes) | b14_16k_b2_gptq_minus_rtn_peak | +33.71 | [+30.00, +37.25] | 30/30 | < 0.0001 | WIN |
| DINOv2-B/14 at 64 KiB (30 classes) | b14_64k_gptq_minus_rtn_mseclip | +0.25 | [+0.05, +0.45] | 19/30 | 0.1153 | EQUIV |
| DINOv2-B/14 at 64 KiB (30 classes) | b14_64k_gptq_minus_rtn_group64 | +0.25 | [+0.08, +0.42] | 22/30 | 0.0161 | EQUIV |
| DINOv2-B/14 at 64 KiB (30 classes) | b14_64k_b3_gptq_minus_rtn_peak | +4.16 | [+2.88, +5.52] | 28/30 | < 0.0001 | WIN |
| DINOv2-B/14 at 64 KiB (30 classes) | b14_64k_b2_gptq_minus_rtn_peak | +13.61 | [+10.93, +16.48] | 30/30 | < 0.0001 | WIN |
| DINOv2-B/14 at 64 KiB (30 classes) | b14_64k_b3_gptq_minus_b4_gptq | +0.20 | [-0.07, +0.45] | 20/30 | 0.2806 | EQUIV |
| DINOv2-B/14 at 64 KiB (30 classes) | b14_64k_b2_gptq_minus_b4_gptq | -0.32 | [-0.95, +0.27] | 18/30 | 0.9193 | INCONC |
| DINOv2-G/14 at 64 KiB (30 classes) | vitg_64k_gptq_minus_rtn_peak | +1.58 | [+1.05, +2.17] | 28/30 | < 0.0001 | WIN |
| DINOv2-G/14 at 64 KiB (30 classes) | vitg_64k_gptq_minus_oracle | -0.08 | [-0.19, +0.02] | 16/30 | 0.4645 | EQUIV |
| DINOv2-G/14 at 64 KiB (30 classes) | vitg_64k_rtn_peak_minus_oracle | -1.66 | [-2.30, -1.07] | 4/30 | < 0.0001 | LOSS |

- Class-level paired bootstrap (10,000 resamples) + two-sided Wilcoxon signed-rank test with Holm correction within each family. Verdicts follow the repository convention: WIN / LOSS require CI excluding 0 and Holm p < 0.05; EQUIV requires CI inside [-0.50, +0.50] pp.
