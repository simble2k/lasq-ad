# Ultra-Lightweight Local Subspace AD — `screen` Summary
- Wall time: **98.44 min** | Rows: **2772** | Classes (6): `mvtec_ad/cable, mvtec_ad/carpet, mvtec_ad/screw, visa/cashew, visa/chewinggum, visa/pcb3`
- Matched locked SOTA baselines: **15** (from `data/sota_lowmem/sota_lowmem_per_class.csv`)

## 1. Unified 15-SOTA Leaderboard (Macro & Tier Breakdown)
| Rank | Method | Type | TF? | AUPRO@5 | AUPRO@30 | PixAP | I-AUC | Hard-2 | Med-2 | Easy-2 | Shared (MiB) | Class (KiB) |
| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | LocalSubspaceAD-B | Heavy SOTA | Yes | 86.33 | 97.37 | 57.78 | 98.92 | 81.92 | 84.48 | 92.60 | 124.58 | 92141.8 |
| 2 | SubspaceAD-G | Heavy SOTA | Yes | 84.88 | 96.55 | 60.82 | 98.07 | 78.48 | 84.93 | 91.22 | 1573.15 | 6020.0 |
| 3 | Comp-INT8 (256 KiB) | Main Paper | Yes | 84.23 | 96.25 | 60.63 | 95.86 | 75.96 | 82.88 | 93.84 | 124.58 | 249.3 |
| 4 | **OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k32_fp32_full** | Ours (local) | Yes | **83.88** | 95.83 | 63.09 | 95.57 | 75.21 | 81.38 | 95.06 | 54.71 | 6259.5 |
| 5 | **OURS: dinov3_s16 / mid / 2s_low_hi / loc_k32_fp32_full** | Ours (local) | Yes | **83.82** | 96.06 | 62.72 | 96.15 | 75.07 | 81.57 | 94.83 | 41.17 | 6320.2 |
| 6 | **OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k32_b4_1024k** | Ours (local) | Yes | **83.82** | 95.79 | 62.72 | 95.66 | 74.96 | 81.42 | 95.08 | 54.71 | 795.0 |
| 7 | **OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k8_adapt_b4_256k** | Ours (local) | Yes | **83.79** | 95.64 | 61.74 | 94.81 | 74.81 | 81.63 | 94.95 | 54.71 | 196.0 |
| 8 | **OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k32_b4_full** | Ours (local) | Yes | **83.79** | 95.78 | 62.70 | 95.65 | 74.93 | 81.35 | 95.08 | 54.71 | 796.9 |
| 9 | **OURS: dinov3_s16 / mid / 2s_low_hi / loc_k32_b4_1024k** | Ours (local) | Yes | **83.70** | 96.03 | 62.64 | 96.04 | 74.84 | 81.49 | 94.77 | 41.17 | 803.2 |
| 10 | **OURS: dinov3_s16 / mid / 2s_low_hi / loc_k32_b4_full** | Ours (local) | Yes | **83.70** | 96.03 | 62.62 | 96.04 | 74.84 | 81.47 | 94.78 | 41.17 | 804.6 |
| 11 | **OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k16_b4_512k** | Ours (local) | Yes | **83.61** | 95.67 | 62.52 | 95.22 | 73.79 | 81.99 | 95.06 | 54.71 | 408.1 |
| 12 | **OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k8_b4_256k_soft** | Ours (local) | Yes | **83.61** | 95.63 | 61.73 | 94.65 | 74.08 | 81.60 | 95.13 | 54.71 | 207.0 |
| 13 | **OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k8_fp32_full** | Ours (local) | Yes | **83.56** | 95.59 | 61.96 | 94.59 | 74.07 | 81.51 | 95.11 | 54.71 | 1649.5 |
| 14 | Comp-LDCT-GPTQ4 (64 KiB) | Main Paper | Yes | 82.97 | 95.95 | 61.88 | 95.81 | 73.66 | 81.32 | 93.94 | 124.58 | 64.0 |
| 15 | RAD | Heavy SOTA | Yes | 82.86 | 96.03 | 66.25 | 98.92 | 74.90 | 81.24 | 92.43 | 326.70 | 4132240.0 |
| 16 | **OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k4_b4_64k** | Ours (local) | Yes | **82.37** | 95.25 | 61.01 | 94.13 | 72.23 | 80.28 | 94.60 | 54.71 | 64.0 |
| 17 | ProCon | Heavy SOTA | No | 81.70 | 94.97 | 66.14 | 99.30 | 76.77 | 79.58 | 88.75 | 330.28 | 343910.0 |
| 18 | ADiT-S | Supervised-init | No | 80.63 | 94.83 | 65.33 | 97.33 | 74.60 | 76.78 | 90.50 | 11.94 | 1010934.8 |
| 19 | ADiT-B | Supervised-init | No | 80.39 | 94.05 | 67.31 | 97.52 | 73.28 | 77.45 | 90.46 | 20.98 | 1347913.0 |
| 20 | AnomalyDINO-S | Memory SOTA | Yes | 75.57 | 91.57 | 55.84 | 97.82 | 65.81 | 77.60 | 83.31 | 84.14 | 673796.3 |
| 21 | STFPM-MobileNetV2 | Edge SOTA | No | 62.19 | 85.83 | 37.88 | 87.69 | 60.14 | 52.84 | 73.58 | 0.95 | 972.0 |
| 22 | PatchCore WRN50 1% | Memory SOTA | Yes | 61.90 | 88.38 | 51.11 | 96.86 | 49.63 | 64.46 | 71.61 | 94.99 | 26953.3 |
| 23 | PatchCore-Edge | Edge SOTA | Yes | 50.65 | 82.92 | 36.79 | 92.67 | 52.25 | 52.54 | 47.16 | 0.95 | 6250.6 |
| 24 | PaDiM-Edge | Edge SOTA | Yes | 49.69 | 84.35 | 37.25 | 90.19 | 38.90 | 52.49 | 57.66 | 2.13 | 2443.9 |
| 25 | PatchCore-Lite | Ultra-Edge | Yes | 42.11 | 75.73 | 34.06 | 86.73 | 43.07 | 38.65 | 44.61 | 0.95 | 238.1 |
| 26 | PaDiM-Lite | Ultra-Edge | Yes | 33.38 | 67.38 | 28.40 | 76.23 | 17.98 | 30.20 | 51.95 | 2.13 | 85.8 |

## 2. Paired Head-to-Head & Break-Even N (`OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k8_adapt_b4_256k` vs 15 SOTA)
| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| LocalSubspaceAD-B | 86.33 | -2.54 | +3.96 | -4.11 | 3/0/3 | Always (M>=1) |
| SubspaceAD-G | 84.88 | -1.08 | +0.92 | -3.26 | 4/0/2 | Always (M>=1) |
| Comp-INT8 (256 KiB) | 84.23 | -0.43 | +1.10 | -1.05 | 4/0/2 | Always (M>=1) |
| Comp-LDCT-GPTQ4 (64 KiB) | 82.97 | +0.82 | -0.15 | -1.01 | 4/0/2 | M<=542 |
| RAD | 82.86 | +0.94 | -4.51 | -4.11 | 4/0/2 | Always (M>=1) |
| ProCon | 81.70 | +2.10 | -4.41 | -4.50 | 4/0/2 | Always (M>=1) |
| ADiT-S | 80.63 | +3.17 | -3.59 | -2.52 | 4/0/2 | M>=1 |
| ADiT-B | 80.39 | +3.40 | -5.57 | -2.71 | 4/0/2 | M>=1 |
| AnomalyDINO-S | 75.57 | +8.22 | +5.90 | -3.01 | 5/0/1 | Always (M>=1) |
| STFPM-MobileNetV2 | 62.19 | +21.61 | +23.85 | +7.12 | 6/0/0 | M>=71 |
| PatchCore WRN50 1% | 61.90 | +21.90 | +10.62 | -2.05 | 6/0/0 | Always (M>=1) |
| PatchCore-Edge | 50.65 | +33.15 | +24.94 | +2.14 | 6/0/0 | M>=10 |
| PaDiM-Edge | 49.69 | +34.11 | +24.49 | +4.62 | 6/0/0 | M>=24 |
| PatchCore-Lite | 42.11 | +41.68 | +27.67 | +8.08 | 6/0/0 | M>=1308 |
| PaDiM-Lite | 33.38 | +50.42 | +33.34 | +18.58 | 6/0/0 | Larger |

## 3. Multi-SKU Total Footprint (MiB at M = 1, 50, 200, 1000)
| Method | Shared (MiB) | Class (KiB) | M=1 | M=50 | M=200 | M=1,000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LocalSubspaceAD-B | 124.58 | 92141.8 | 214.6 | 4623.7 | 18121.0 | 90106.8 |
| SubspaceAD-G | 1573.15 | 6020.0 | 1579.0 | 1867.1 | 2748.9 | 7452.1 |
| Comp-INT8 (256 KiB) | 124.58 | 249.3 | 124.8 | 136.8 | 173.3 | 368.0 |
| OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k32_fp32_full | 54.71 | 6259.5 | 60.8 | 360.4 | 1277.3 | 6167.5 |
| OURS: dinov3_s16 / mid / 2s_low_hi / loc_k32_fp32_full | 41.17 | 6320.2 | 47.3 | 349.8 | 1275.6 | 6213.2 |
| OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k32_b4_1024k | 54.71 | 795.0 | 55.5 | 93.5 | 210.0 | 831.1 |
| OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k8_adapt_b4_256k | 54.71 | 196.0 | 54.9 | 64.3 | 93.0 | 246.1 |
| OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k32_b4_full | 54.71 | 796.9 | 55.5 | 93.6 | 210.4 | 832.9 |
| OURS: dinov3_s16 / mid / 2s_low_hi / loc_k32_b4_1024k | 41.17 | 803.2 | 42.0 | 80.4 | 198.1 | 825.6 |
| OURS: dinov3_s16 / mid / 2s_low_hi / loc_k32_b4_full | 41.17 | 804.6 | 42.0 | 80.5 | 198.3 | 826.9 |
| OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k16_b4_512k | 54.71 | 408.1 | 55.1 | 74.6 | 134.4 | 453.2 |
| OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k8_b4_256k_soft | 54.71 | 207.0 | 54.9 | 64.8 | 95.2 | 256.9 |
| OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k8_fp32_full | 54.71 | 1649.5 | 56.3 | 135.2 | 376.9 | 1665.6 |
| Comp-LDCT-GPTQ4 (64 KiB) | 124.58 | 64.0 | 124.6 | 127.7 | 137.1 | 187.1 |
| RAD | 326.70 | 4132240.0 | 4362.1 | 202096.2 | 807404.8 | 4035717.3 |
| OURS: dinov3_sp16 / mid / 2s_low_hi / loc_k4_b4_64k | 54.71 | 64.0 | 54.8 | 57.8 | 67.2 | 117.2 |
| ProCon | 330.28 | 343910.0 | 666.1 | 17122.8 | 67500.2 | 336179.9 |
| ADiT-S | 11.94 | 1010934.8 | 999.2 | 49374.0 | 197460.1 | 987253.0 |
| ADiT-B | 20.98 | 1347913.0 | 1337.3 | 65837.0 | 263285.2 | 1316342.3 |
| AnomalyDINO-S | 84.14 | 673796.3 | 742.1 | 32984.3 | 131685.0 | 658088.3 |
| STFPM-MobileNetV2 | 0.95 | 972.0 | 1.9 | 48.4 | 190.8 | 950.2 |
| PatchCore WRN50 1% | 94.99 | 26953.3 | 121.3 | 1411.1 | 5359.3 | 26416.6 |
| PatchCore-Edge | 0.95 | 6250.6 | 7.0 | 306.2 | 1221.8 | 6105.1 |
| PaDiM-Edge | 2.13 | 2443.9 | 4.5 | 121.5 | 479.4 | 2388.8 |
| PatchCore-Lite | 0.95 | 238.1 | 1.2 | 12.6 | 47.5 | 233.5 |
| PaDiM-Lite | 2.13 | 85.8 | 2.2 | 6.3 | 18.9 | 85.9 |

## 4. Spectrum Audit (`k_top / D` at 99% Variance)
| Backbone :: Block Mode | Mean `k_top/D` | Min | Max |
| :--- | ---: | ---: | ---: |
| `dinov2_s14::coarse_late_fine_mid` | 0.736 | 0.688 | 0.803 |
| `dinov2_s14::mid` | 0.778 | 0.740 | 0.829 |
| `dinov2_s14::mid_late` | 0.711 | 0.658 | 0.790 |
| `dinov3_cnxt_tiny::coarse_late_fine_mid` | 0.401 | 0.310 | 0.608 |
| `dinov3_cnxt_tiny::mid` | 0.470 | 0.315 | 0.629 |
| `dinov3_cnxt_tiny::mid_late` | 0.604 | 0.454 | 0.754 |
| `dinov3_s16::coarse_late_fine_mid` | 0.632 | 0.589 | 0.694 |
| `dinov3_s16::mid` | 0.662 | 0.616 | 0.699 |
| `dinov3_s16::mid_late` | 0.600 | 0.557 | 0.684 |
| `dinov3_s16_eupe::coarse_late_fine_mid` | 0.486 | 0.451 | 0.551 |
| `dinov3_s16_eupe::mid` | 0.477 | 0.453 | 0.508 |
| `dinov3_s16_eupe::mid_late` | 0.490 | 0.445 | 0.587 |
| `dinov3_sp16::coarse_late_fine_mid` | 0.623 | 0.546 | 0.706 |
| `dinov3_sp16::mid` | 0.712 | 0.656 | 0.763 |
| `dinov3_sp16::mid_late` | 0.554 | 0.475 | 0.663 |
| `dinov3_t16_eupe::coarse_late_fine_mid` | 0.528 | 0.438 | 0.578 |
| `dinov3_t16_eupe::mid` | 0.510 | 0.357 | 0.604 |
| `dinov3_t16_eupe::mid_late` | 0.529 | 0.461 | 0.596 |
| `eva02_t14::coarse_late_fine_mid` | 0.731 | 0.555 | 0.849 |
| `eva02_t14::mid` | 0.687 | 0.508 | 0.815 |
| `eva02_t14::mid_late` | 0.767 | 0.609 | 0.883 |

## 5. 4/3/2-Bit LDCT-GPTQ Proposition 1 Telemetry
| Bit-Width | Evals | `% ||Δ||_2 < 1` | Max `||Δ||_2` | Prop. 1 Pass % | Mean Energy Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `4bit` | 1890 | 100.0% | 0.8639 | 100.0% | 1.057x |
| `3bit` | 252 | 98.5% | 1.2194 | 100.0% | 1.408x |
| `2bit` | 252 | 0.2% | 7.2050 | 100.0% | 2.337x |

## 6. `dinov2_s14` Parity Check vs Locked `dinov2s_16k_dev27_per_class.csv`
- Matched classes: **6** | Observed `glob_comp_64k`: **81.311%** | Locked `s14_lasq_full`: **81.312%** | Delta: **-0.001 pp**
