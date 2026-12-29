# Ultra-Lightweight Local Subspace AD — `refine_local` Summary
- Wall time: **24.66 min** | Rows: **420** | Classes (6): `mvtec_ad/cable, mvtec_ad/carpet, mvtec_ad/screw, visa/cashew, visa/chewinggum, visa/pcb3`
- Matched locked SOTA baselines: **15** (from `data/sota_lowmem/sota_lowmem_per_class.csv`)

## 1. Unified 15-SOTA Leaderboard (Macro & Tier Breakdown)
| Rank | Method | Type | TF? | AUPRO@5 | AUPRO@30 | PixAP | I-AUC | Hard-2 | Med-2 | Easy-2 | Shared (MiB) | Class (KiB) |
| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | Ours (local) | Yes | **86.62** | 96.60 | 65.90 | 97.72 | 80.71 | 84.88 | 94.28 | 54.71 | 9037.7 |
| 2 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | Yes | **86.47** | 96.19 | 65.85 | 97.73 | 81.61 | 84.44 | 93.35 | 54.71 | 1023.1 |
| 3 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | Yes | **86.42** | 96.35 | 65.71 | 97.65 | 81.13 | 84.27 | 93.86 | 54.71 | 987.5 |
| 4 | LocalSubspaceAD-B | Heavy SOTA | Yes | 86.33 | 97.37 | 57.78 | 98.92 | 81.92 | 84.48 | 92.60 | 124.58 | 92141.8 |
| 5 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | Ours (local) | Yes | **86.07** | 96.67 | 63.92 | 97.56 | 80.09 | 84.15 | 93.98 | 41.17 | 9213.4 |
| 6 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | Yes | **85.65** | 96.17 | 63.86 | 97.43 | 81.09 | 82.90 | 92.95 | 41.17 | 1004.0 |
| 7 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | Yes | **85.54** | 96.01 | 63.79 | 97.43 | 81.38 | 82.33 | 92.92 | 41.17 | 1023.1 |
| 8 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | Ours (local) | Yes | **85.54** | 96.14 | 63.96 | 96.62 | 79.81 | 83.12 | 93.69 | 54.71 | 493.2 |
| 9 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_divm** | Ours (local) | Yes | **85.22** | 95.90 | 64.54 | 96.45 | 78.06 | 83.32 | 94.29 | 54.71 | 6265.5 |
| 10 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_divm** | Ours (local) | Yes | **85.17** | 95.86 | 64.47 | 96.38 | 77.98 | 83.27 | 94.27 | 54.71 | 795.7 |
| 11 | **OURS: dinov3_s16 / mid / 1s_mid / loc_k32_b4_1024k_raw** | Ours (local) | Yes | **84.97** | 96.48 | 60.39 | 97.05 | 76.68 | 84.42 | 93.79 | 41.17 | 772.7 |
| 12 | SubspaceAD-G | Heavy SOTA | Yes | 84.88 | 96.55 | 60.82 | 98.07 | 78.48 | 84.93 | 91.22 | 1573.15 | 6020.0 |
| 13 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | Ours (local) | Yes | **84.84** | 95.85 | 62.50 | 95.67 | 78.16 | 82.76 | 93.60 | 54.71 | 246.0 |
| 14 | Comp-INT8 (256 KiB) | Main Paper | Yes | 84.23 | 96.25 | 60.63 | 95.86 | 75.96 | 82.88 | 93.84 | 124.58 | 249.3 |
| 15 | Comp-LDCT-GPTQ4 (64 KiB) | Main Paper | Yes | 82.97 | 95.95 | 61.88 | 95.81 | 73.66 | 81.32 | 93.94 | 124.58 | 64.0 |
| 16 | RAD | Heavy SOTA | Yes | 82.86 | 96.03 | 66.25 | 98.92 | 74.90 | 81.24 | 92.43 | 326.70 | 4132240.0 |
| 17 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k4_b4_64k_divm** | Ours (local) | Yes | **82.80** | 95.17 | 61.37 | 94.48 | 73.40 | 81.44 | 93.57 | 54.71 | 64.0 |
| 18 | ProCon | Heavy SOTA | No | 81.70 | 94.97 | 66.14 | 99.30 | 76.77 | 79.58 | 88.75 | 330.28 | 343910.0 |
| 19 | ADiT-S | Supervised-init | No | 80.63 | 94.83 | 65.33 | 97.33 | 74.60 | 76.78 | 90.50 | 11.94 | 1010934.8 |
| 20 | ADiT-B | Supervised-init | No | 80.39 | 94.05 | 67.31 | 97.52 | 73.28 | 77.45 | 90.46 | 20.98 | 1347913.0 |
| 21 | AnomalyDINO-S | Memory SOTA | Yes | 75.57 | 91.57 | 55.84 | 97.82 | 65.81 | 77.60 | 83.31 | 84.14 | 673796.3 |
| 22 | STFPM-MobileNetV2 | Edge SOTA | No | 62.19 | 85.83 | 37.88 | 87.69 | 60.14 | 52.84 | 73.58 | 0.95 | 972.0 |
| 23 | PatchCore WRN50 1% | Memory SOTA | Yes | 61.90 | 88.38 | 51.11 | 96.86 | 49.63 | 64.46 | 71.61 | 94.99 | 26953.3 |
| 24 | PatchCore-Edge | Edge SOTA | Yes | 50.65 | 82.92 | 36.79 | 92.67 | 52.25 | 52.54 | 47.16 | 0.95 | 6250.6 |
| 25 | PaDiM-Edge | Edge SOTA | Yes | 49.69 | 84.35 | 37.25 | 90.19 | 38.90 | 52.49 | 57.66 | 2.13 | 2443.9 |
| 26 | PatchCore-Lite | Ultra-Edge | Yes | 42.11 | 75.73 | 34.06 | 86.73 | 43.07 | 38.65 | 44.61 | 0.95 | 238.1 |
| 27 | PaDiM-Lite | Ultra-Edge | Yes | 33.38 | 67.38 | 28.40 | 76.23 | 17.98 | 30.20 | 51.95 | 2.13 | 85.8 |

## 2. Paired Head-to-Head & Break-Even N (`OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual` vs 15 SOTA)
| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| LocalSubspaceAD-B | 86.33 | -1.49 | +4.73 | -3.26 | 3/0/3 | Always (M>=1) |
| SubspaceAD-G | 84.88 | -0.04 | +1.69 | -2.41 | 3/0/3 | Always (M>=1) |
| Comp-INT8 (256 KiB) | 84.23 | +0.61 | +1.87 | -0.19 | 4/0/2 | Always (M>=1) |
| Comp-LDCT-GPTQ4 (64 KiB) | 82.97 | +1.86 | +0.62 | -0.15 | 4/0/2 | M<=393 |
| RAD | 82.86 | +1.98 | -3.74 | -3.25 | 3/0/3 | Always (M>=1) |
| ProCon | 81.70 | +3.14 | -3.64 | -3.64 | 4/0/2 | Always (M>=1) |
| ADiT-S | 80.63 | +4.21 | -2.83 | -1.67 | 4/0/2 | M>=1 |
| ADiT-B | 80.39 | +4.45 | -4.81 | -1.85 | 4/0/2 | M>=1 |
| AnomalyDINO-S | 75.57 | +9.27 | +6.66 | -2.15 | 5/0/1 | Always (M>=1) |
| STFPM-MobileNetV2 | 62.19 | +22.65 | +24.62 | +7.97 | 6/0/0 | M>=76 |
| PatchCore WRN50 1% | 61.90 | +22.94 | +11.39 | -1.19 | 6/0/0 | Always (M>=1) |
| PatchCore-Edge | 50.65 | +34.19 | +25.71 | +2.99 | 6/0/0 | M>=10 |
| PaDiM-Edge | 49.69 | +35.16 | +25.25 | +5.47 | 6/0/0 | M>=25 |
| PatchCore-Lite | 42.11 | +42.73 | +28.44 | +8.94 | 6/0/0 | Larger |
| PaDiM-Lite | 33.38 | +51.46 | +34.10 | +19.44 | 6/0/0 | Larger |

## 3. Multi-SKU Total Footprint (MiB at M = 1, 50, 200, 1000)
| Method | Shared (MiB) | Class (KiB) | M=1 | M=50 | M=200 | M=1,000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual | 54.71 | 9037.7 | 63.5 | 496.0 | 1819.9 | 8880.6 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq | 54.71 | 1023.1 | 55.7 | 104.7 | 254.5 | 1053.8 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual | 54.71 | 987.5 | 55.7 | 102.9 | 247.6 | 1019.0 |
| LocalSubspaceAD-B | 124.58 | 92141.8 | 214.6 | 4623.7 | 18121.0 | 90106.8 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_fp32_dual | 41.17 | 9213.4 | 50.2 | 491.0 | 1840.7 | 9038.7 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual | 41.17 | 1004.0 | 42.1 | 90.2 | 237.2 | 1021.6 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq | 41.17 | 1023.1 | 42.2 | 91.1 | 241.0 | 1040.3 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual | 54.71 | 493.2 | 55.2 | 78.8 | 151.0 | 536.4 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_divm | 54.71 | 6265.5 | 60.8 | 360.6 | 1278.4 | 6173.4 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_divm | 54.71 | 795.7 | 55.5 | 93.6 | 210.1 | 831.7 |
| OURS: dinov3_s16 / mid / 1s_mid / loc_k32_b4_1024k_raw | 41.17 | 772.7 | 41.9 | 78.9 | 192.1 | 795.7 |
| SubspaceAD-G | 1573.15 | 6020.0 | 1579.0 | 1867.1 | 2748.9 | 7452.1 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual | 54.71 | 246.0 | 55.0 | 66.7 | 102.8 | 295.0 |
| Comp-INT8 (256 KiB) | 124.58 | 249.3 | 124.8 | 136.8 | 173.3 | 368.0 |
| Comp-LDCT-GPTQ4 (64 KiB) | 124.58 | 64.0 | 124.6 | 127.7 | 137.1 | 187.1 |
| RAD | 326.70 | 4132240.0 | 4362.1 | 202096.2 | 807404.8 | 4035717.3 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k4_b4_64k_divm | 54.71 | 64.0 | 54.8 | 57.8 | 67.2 | 117.2 |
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
| `dinov3_s16::mid` | 0.659 | 0.616 | 0.695 |
| `dinov3_sp16::mid` | 0.709 | 0.648 | 0.760 |

## 5. 4/3/2-Bit LDCT-GPTQ Proposition 1 Telemetry
| Bit-Width | Evals | `% ||Δ||_2 < 1` | Max `||Δ||_2` | Prop. 1 Pass % | Mean Energy Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `4bit` | 360 | 100.0% | 0.7071 | 100.0% | 1.068x |
| `3bit` | 24 | 96.7% | 1.1109 | 100.0% | 1.395x |
