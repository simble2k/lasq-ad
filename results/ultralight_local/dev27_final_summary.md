# Ultra-Lightweight Local Subspace AD — `dev27_final` Summary
- Wall time: **100.91 min** | Rows: **729** | Classes (27): `mvtec_ad/bottle, mvtec_ad/cable, mvtec_ad/capsule, mvtec_ad/carpet, mvtec_ad/grid, mvtec_ad/hazelnut, mvtec_ad/leather, mvtec_ad/metal_nut, mvtec_ad/pill, mvtec_ad/screw, mvtec_ad/tile, mvtec_ad/toothbrush, mvtec_ad/transistor, mvtec_ad/wood, mvtec_ad/zipper, visa/candle, visa/capsules, visa/cashew, visa/chewinggum, visa/fryum, visa/macaroni1, visa/macaroni2, visa/pcb1, visa/pcb2, visa/pcb3, visa/pcb4, visa/pipe_fryum`
- Matched locked baselines: **15** (from `data/sota_lowmem/sota_lowmem_per_class.csv`)

## 1. Unified 15-SOTA Leaderboard (Macro & Tier Breakdown)
| Rank | Method | Type | TF? | AUPRO@5 | AUPRO@30 | PixAP | I-AUC | Hard-2 | Med-2 | Easy-2 | Shared (MiB) | Class (KiB) |
| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | Ours (local) | Yes | **86.28** | 96.30 | 60.56 | 97.52 | 80.71 | 84.88 | 94.28 | 54.71 | 9725.8 |
| 2 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | Yes | **86.22** | 96.13 | 60.73 | 97.51 | 81.63 | 84.44 | 93.33 | 54.71 | 1022.9 |
| 3 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | Yes | **86.13** | 96.14 | 60.55 | 97.50 | 81.13 | 84.30 | 93.84 | 54.71 | 997.1 |
| 4 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | Ours (local) | Yes | **85.90** | 96.25 | 59.20 | 97.34 | 80.09 | 84.15 | 93.98 | 41.17 | 10186.7 |
| 5 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | Yes | **85.68** | 95.96 | 59.27 | 97.39 | 81.08 | 82.98 | 92.96 | 41.17 | 1011.2 |
| 6 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | Ours (local) | Yes | **85.64** | 95.88 | 59.20 | 97.04 | 79.80 | 83.12 | 93.68 | 54.71 | 497.6 |
| 7 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | Yes | **85.58** | 95.92 | 59.34 | 97.53 | 81.38 | 82.46 | 93.00 | 41.17 | 1023.1 |
| 8 | SubspaceAD-G | Heavy SOTA | Yes | 85.30 | 96.24 | 57.62 | 98.75 | 78.48 | 84.93 | 91.22 | 1573.15 | 5851.6 |
| 9 | LocalSubspaceAD-B | Heavy SOTA | Yes | 85.16 | 96.92 | 56.67 | 98.77 | 81.92 | 84.48 | 92.60 | 124.58 | 87372.8 |
| 10 | **OURS: dinov2_s14 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | Yes | **84.97** | 96.39 | 56.06 | 97.98 | 80.86 | 82.68 | 93.00 | 42.07 | 1014.9 |
| 11 | **OURS: dinov2_s14 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | Yes | **84.96** | 96.44 | 55.81 | 97.78 | 80.39 | 82.84 | 93.36 | 42.07 | 944.0 |
| 12 | **OURS: dinov2_s14 / mid / 2s_mid_hi / loc_k32_fp32_dual** | Ours (local) | Yes | **84.91** | 96.48 | 55.49 | 97.77 | 79.91 | 83.02 | 93.40 | 42.07 | 8375.2 |
| 13 | Comp-INT8 (256 KiB) | Main Paper | Yes | 84.81 | 96.01 | 55.84 | 97.50 | 75.96 | 82.88 | 93.84 | 124.58 | 252.2 |
| 14 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | Ours (local) | Yes | **84.52** | 95.41 | 57.56 | 96.31 | 78.23 | 82.76 | 93.61 | 54.71 | 248.7 |
| 15 | Comp-LDCT-GPTQ4 (64 KiB) | Main Paper | Yes | 84.28 | 95.87 | 56.22 | 97.43 | 73.66 | 81.32 | 93.94 | 124.58 | 64.0 |
| 16 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k4_b4_64k_divm** | Ours (local) | Yes | **83.49** | 94.95 | 56.48 | 96.29 | 73.40 | 81.44 | 93.57 | 54.71 | 64.0 |
| 17 | ProCon | Heavy SOTA | No | 82.93 | 95.69 | 61.93 | 99.22 | 76.77 | 79.58 | 88.75 | 330.28 | 356801.5 |
| 18 | ADiT-B | Supervised-init | No | 82.83 | 95.39 | 64.60 | 97.59 | 73.28 | 77.45 | 90.46 | 20.98 | 1398442.7 |
| 19 | RAD | Heavy SOTA | Yes | 82.64 | 96.07 | 60.74 | 98.04 | 74.90 | 81.24 | 92.43 | 326.70 | 4287146.7 |
| 20 | ADiT-S | Supervised-init | No | 82.53 | 95.51 | 63.43 | 97.51 | 74.60 | 76.78 | 90.50 | 11.94 | 1048832.0 |
| 21 | AnomalyDINO-S | Memory SOTA | Yes | 75.38 | 92.03 | 51.80 | 97.21 | 65.81 | 77.60 | 83.31 | 84.14 | 699054.9 |
| 22 | STFPM-MobileNetV2 | Edge SOTA | No | 67.14 | 88.87 | 44.35 | 91.46 | 60.14 | 52.84 | 73.58 | 0.95 | 972.0 |
| 23 | PatchCore WRN50 1% | Memory SOTA | Yes | 63.17 | 88.91 | 48.51 | 95.21 | 49.63 | 64.46 | 71.61 | 94.99 | 27964.0 |
| 24 | PatchCore-Edge | Edge SOTA | Yes | 54.19 | 85.03 | 44.45 | 92.98 | 52.25 | 52.54 | 47.16 | 0.95 | 6250.6 |
| 25 | PaDiM-Edge | Edge SOTA | Yes | 49.05 | 83.99 | 34.64 | 89.42 | 38.90 | 52.49 | 57.66 | 2.13 | 2443.9 |
| 26 | PatchCore-Lite | Ultra-Edge | Yes | 47.35 | 77.79 | 41.60 | 87.47 | 43.07 | 38.65 | 44.61 | 0.95 | 238.1 |
| 27 | PaDiM-Lite | Ultra-Edge | Yes | 36.79 | 72.74 | 25.54 | 79.86 | 17.98 | 30.20 | 51.95 | 2.13 | 85.8 |

### Dataset Split Breakdown (MVTec AD vs VisA vs Combined)
| Rank | Method | MVTec AUPRO@5 | VisA AUPRO@5 | Combined AUPRO@5 | PixAP | I-AUC | Shared (MiB) | Class (KiB) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | 85.71 | 87.00 | **86.28** | 60.56 | 97.52 | 54.71 | 9725.8 |
| 2 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | 85.77 | 86.78 | **86.22** | 60.73 | 97.51 | 54.71 | 1022.9 |
| 3 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | 85.64 | 86.75 | **86.13** | 60.55 | 97.50 | 54.71 | 997.1 |
| 4 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | 85.38 | 86.54 | **85.90** | 59.20 | 97.34 | 41.17 | 10186.7 |
| 5 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | 85.30 | 86.16 | **85.68** | 59.27 | 97.39 | 41.17 | 1011.2 |
| 6 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | 85.13 | 86.28 | **85.64** | 59.20 | 97.04 | 54.71 | 497.6 |
| 7 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | 85.29 | 85.94 | **85.58** | 59.34 | 97.53 | 41.17 | 1023.1 |
| 8 | SubspaceAD-G | 83.79 | 87.18 | 85.30 | 57.62 | 98.75 | 1573.15 | 5851.6 |
| 9 | LocalSubspaceAD-B | 83.69 | 87.00 | 85.16 | 56.67 | 98.77 | 124.58 | 87372.8 |
| 10 | **OURS: dinov2_s14 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | 84.12 | 86.04 | **84.97** | 56.06 | 97.98 | 42.07 | 1014.9 |
| 11 | **OURS: dinov2_s14 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | 83.88 | 86.32 | **84.96** | 55.81 | 97.78 | 42.07 | 944.0 |
| 12 | **OURS: dinov2_s14 / mid / 2s_mid_hi / loc_k32_fp32_dual** | 83.75 | 86.37 | **84.91** | 55.49 | 97.77 | 42.07 | 8375.2 |
| 13 | Comp-INT8 (256 KiB) | 83.48 | 86.48 | 84.81 | 55.84 | 97.50 | 124.58 | 252.2 |
| 14 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | 84.33 | 84.76 | **84.52** | 57.56 | 96.31 | 54.71 | 248.7 |
| 15 | Comp-LDCT-GPTQ4 (64 KiB) | 83.36 | 85.43 | 84.28 | 56.22 | 97.43 | 124.58 | 64.0 |
| 16 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k4_b4_64k_divm** | 83.83 | 83.06 | **83.49** | 56.48 | 96.29 | 54.71 | 64.0 |
| 17 | ProCon | 84.86 | 80.51 | 82.93 | 61.93 | 99.22 | 330.28 | 356801.5 |
| 18 | ADiT-B | 84.31 | 80.99 | 82.83 | 64.60 | 97.59 | 20.98 | 1398442.7 |
| 19 | RAD | 85.25 | 79.38 | 82.64 | 60.74 | 98.04 | 326.70 | 4287146.7 |
| 20 | ADiT-S | 83.89 | 80.83 | 82.53 | 63.43 | 97.51 | 11.94 | 1048832.0 |
| 21 | AnomalyDINO-S | 76.05 | 74.54 | 75.38 | 51.80 | 97.21 | 84.14 | 699054.9 |
| 22 | STFPM-MobileNetV2 | 71.28 | 61.95 | 67.14 | 44.35 | 91.46 | 0.95 | 972.0 |
| 23 | PatchCore WRN50 1% | 68.08 | 57.03 | 63.17 | 48.51 | 95.21 | 94.99 | 27964.0 |
| 24 | PatchCore-Edge | 58.13 | 49.26 | 54.19 | 44.45 | 92.98 | 0.95 | 6250.6 |
| 25 | PaDiM-Edge | 58.13 | 37.70 | 49.05 | 34.64 | 89.42 | 2.13 | 2443.9 |
| 26 | PatchCore-Lite | 52.60 | 40.79 | 47.35 | 41.60 | 87.47 | 0.95 | 238.1 |
| 27 | PaDiM-Lite | 47.51 | 23.40 | 36.79 | 25.54 | 79.86 | 2.13 | 85.8 |

## 2. Paired Head-to-Head & Break-Even N — Best Overall (`OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual` vs 15 SOTA)
| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | 95% CI | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- |
| SubspaceAD-G | 85.30 | +0.99 | [-0.50, +2.56] | +2.95 | -1.23 | 15/0/12 | M<=401 |
| LocalSubspaceAD-B | 85.16 | +1.12 | [-0.39, +2.58] | +3.90 | -1.25 | 16/0/11 | Always (M>=1) |
| Comp-INT8 (256 KiB) | 84.81 | +1.47 | [+0.36, +2.75] | +4.72 | +0.02 | 17/0/10 | M<=7 |
| Comp-LDCT-GPTQ4 (64 KiB) | 84.28 | +2.00 | [+0.79, +3.34] | +4.34 | +0.09 | 20/0/7 | M<=7 |
| ProCon | 82.93 | +3.36 | [+1.11, +5.63] | -1.37 | -1.70 | 22/0/5 | Always (M>=1) |
| ADiT-B | 82.83 | +3.45 | [+0.40, +6.04] | -4.03 | -0.07 | 21/1/5 | M>=1 |
| RAD | 82.64 | +3.65 | [+0.85, +6.25] | -0.17 | -0.52 | 22/0/5 | Always (M>=1) |
| ADiT-S | 82.53 | +3.76 | [+0.77, +6.43] | -2.87 | +0.01 | 22/1/4 | M>=1 |
| AnomalyDINO-S | 75.38 | +10.91 | [+8.33, +13.63] | +8.76 | +0.31 | 26/0/1 | Always (M>=1) |
| STFPM-MobileNetV2 | 67.14 | +19.15 | [+14.91, +23.62] | +16.21 | +6.06 | 25/0/2 | Larger |
| PatchCore WRN50 1% | 63.17 | +23.11 | [+17.88, +28.10] | +12.05 | +2.31 | 26/0/1 | Always (M>=1) |
| PatchCore-Edge | 54.19 | +32.10 | [+25.45, +38.47] | +16.11 | +4.54 | 26/0/1 | Larger |
| PaDiM-Edge | 49.05 | +37.23 | [+29.76, +44.72] | +25.93 | +8.10 | 26/0/1 | Larger |
| PatchCore-Lite | 47.35 | +38.93 | [+31.92, +45.72] | +18.96 | +10.05 | 26/0/1 | Larger |
| PaDiM-Lite | 36.79 | +49.49 | [+41.24, +57.54] | +35.02 | +17.67 | 27/0/0 | Larger |

### 2b. Paired Head-to-Head & Break-Even N — Best ≤256 KiB (`OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual` vs 15 SOTA)
| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | 95% CI | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- |
| SubspaceAD-G | 85.30 | -0.78 | [-2.79, +1.21] | -0.06 | -2.44 | 10/1/16 | Always (M>=1) |
| LocalSubspaceAD-B | 85.16 | -0.64 | [-2.85, +1.46] | +0.89 | -2.46 | 14/0/13 | Always (M>=1) |
| Comp-INT8 (256 KiB) | 84.81 | -0.29 | [-1.81, +1.40] | +1.72 | -1.19 | 11/1/15 | Always (M>=1) |
| Comp-LDCT-GPTQ4 (64 KiB) | 84.28 | +0.24 | [-1.33, +1.92] | +1.34 | -1.12 | 12/1/14 | M<=387 |
| ProCon | 82.93 | +1.59 | [-1.30, +4.30] | -4.37 | -2.90 | 19/0/8 | Always (M>=1) |
| ADiT-B | 82.83 | +1.69 | [-1.52, +4.62] | -7.04 | -1.28 | 18/0/9 | M>=1 |
| RAD | 82.64 | +1.88 | [-1.04, +4.48] | -3.18 | -1.73 | 18/2/7 | Always (M>=1) |
| ADiT-S | 82.53 | +1.99 | [-1.30, +5.00] | -5.87 | -1.20 | 17/1/9 | M>=1 |
| AnomalyDINO-S | 75.38 | +9.14 | [+6.52, +12.02] | +5.75 | -0.90 | 24/0/3 | Always (M>=1) |
| STFPM-MobileNetV2 | 67.14 | +17.38 | [+13.03, +21.96] | +13.21 | +4.86 | 25/0/2 | M>=77 |
| PatchCore WRN50 1% | 63.17 | +21.35 | [+15.99, +26.56] | +9.05 | +1.11 | 26/0/1 | Always (M>=1) |
| PatchCore-Edge | 54.19 | +30.33 | [+23.24, +37.04] | +13.11 | +3.34 | 26/0/1 | M>=10 |
| PaDiM-Edge | 49.05 | +35.47 | [+27.82, +42.96] | +22.92 | +6.89 | 26/0/1 | M>=25 |
| PatchCore-Lite | 47.35 | +37.17 | [+29.94, +44.12] | +15.96 | +8.84 | 26/0/1 | Larger |
| PaDiM-Lite | 36.79 | +47.73 | [+39.52, +55.56] | +32.02 | +16.46 | 27/0/0 | Larger |

## 3. Multi-SKU Total Footprint (MiB at M = 1, 50, 200, 1000)
| Method | Shared (MiB) | Class (KiB) | M=1 | M=50 | M=200 | M=1,000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual | 54.71 | 9725.8 | 64.2 | 529.6 | 1954.3 | 9552.5 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq | 54.71 | 1022.9 | 55.7 | 104.7 | 254.5 | 1053.7 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual | 54.71 | 997.1 | 55.7 | 103.4 | 249.4 | 1028.4 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_fp32_dual | 41.17 | 10186.7 | 51.1 | 538.6 | 2030.8 | 9989.1 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual | 41.17 | 1011.2 | 42.2 | 90.5 | 238.7 | 1028.7 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual | 54.71 | 497.6 | 55.2 | 79.0 | 151.9 | 540.7 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq | 41.17 | 1023.1 | 42.2 | 91.1 | 241.0 | 1040.3 |
| SubspaceAD-G | 1573.15 | 5851.6 | 1578.9 | 1858.9 | 2716.0 | 7287.6 |
| LocalSubspaceAD-B | 124.58 | 87372.8 | 209.9 | 4390.8 | 17189.6 | 85449.6 |
| OURS: dinov2_s14 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq | 42.07 | 1014.9 | 43.1 | 91.6 | 240.3 | 1033.2 |
| OURS: dinov2_s14 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual | 42.07 | 944.0 | 43.0 | 88.2 | 226.4 | 963.9 |
| OURS: dinov2_s14 / mid / 2s_mid_hi / loc_k32_fp32_dual | 42.07 | 8375.2 | 50.2 | 451.0 | 1677.8 | 8221.0 |
| Comp-INT8 (256 KiB) | 124.58 | 252.2 | 124.8 | 136.9 | 173.8 | 370.9 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual | 54.71 | 248.7 | 55.0 | 66.9 | 103.3 | 297.6 |
| Comp-LDCT-GPTQ4 (64 KiB) | 124.58 | 64.0 | 124.6 | 127.7 | 137.1 | 187.1 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k4_b4_64k_divm | 54.71 | 64.0 | 54.8 | 57.8 | 67.2 | 117.2 |
| ProCon | 330.28 | 356801.5 | 678.7 | 17752.2 | 70018.1 | 348769.2 |
| ADiT-B | 20.98 | 1398442.7 | 1386.7 | 68304.3 | 273154.3 | 1365687.7 |
| RAD | 326.70 | 4287146.7 | 4513.4 | 209660.0 | 837660.0 | 4186993.4 |
| ADiT-S | 11.94 | 1048832.0 | 1036.2 | 51224.4 | 204861.9 | 1024261.9 |
| AnomalyDINO-S | 84.14 | 699054.9 | 766.8 | 34217.7 | 136618.3 | 682754.9 |
| STFPM-MobileNetV2 | 0.95 | 972.0 | 1.9 | 48.4 | 190.8 | 950.2 |
| PatchCore WRN50 1% | 94.99 | 27964.0 | 122.3 | 1460.4 | 5556.7 | 27403.6 |
| PatchCore-Edge | 0.95 | 6250.6 | 7.0 | 306.2 | 1221.8 | 6105.1 |
| PaDiM-Edge | 2.13 | 2443.9 | 4.5 | 121.5 | 479.4 | 2388.8 |
| PatchCore-Lite | 0.95 | 238.1 | 1.2 | 12.6 | 47.5 | 233.5 |
| PaDiM-Lite | 2.13 | 85.8 | 2.2 | 6.3 | 18.9 | 85.9 |

## 4. Spectrum Audit (`k_top / D` at 99% Variance)
| Backbone :: Block Mode | Mean `k_top/D` | Min | Max |
| :--- | ---: | ---: | ---: |
| `dinov2_s14::mid` | 0.758 | 0.658 | 0.827 |
| `dinov3_s16::mid` | 0.629 | 0.477 | 0.694 |
| `dinov3_sp16::mid` | 0.689 | 0.562 | 0.758 |

## 5. 4/3/2-Bit LDCT-GPTQ Proposition 1 Telemetry
| Bit-Width | Evals | `% ||Δ||_2 < 1` | Max `||Δ||_2` | Prop. 1 Pass % | Mean Energy Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `4bit` | 567 | 100.0% | 0.7349 | 100.0% | 1.073x |
| `3bit` | 81 | 95.1% | 1.3113 | 100.0% | 1.393x |
