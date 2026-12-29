# Ultra-Lightweight Local Subspace AD — `res_sweep` Summary
- Wall time: **65.19 min** | Rows: **1728** | Classes (6): `mvtec_ad/cable, mvtec_ad/carpet, mvtec_ad/screw, visa/cashew, visa/chewinggum, visa/pcb3`
- Matched locked SOTA baselines: **15** (from `data/sota_lowmem/sota_lowmem_per_class.csv`)

## 1. Unified 15-SOTA Leaderboard (Macro & Tier Breakdown)
| Rank | Method | Type | TF? | AUPRO@5 | AUPRO@30 | PixAP | I-AUC | Hard-2 | Med-2 | Easy-2 | Shared (MiB) | Class (KiB) |
| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | LocalSubspaceAD-B | Heavy SOTA | Yes | 86.33 | 97.37 | 57.78 | 98.92 | 81.92 | 84.48 | 92.60 | 124.58 | 92141.8 |
| 2 | **OURS: dinov3_s16 / mid / 1s_mid / loc_k32_fp32_full** | Ours (local) | Yes | **85.02** | 96.48 | 60.46 | 97.08 | 76.76 | 84.50 | 93.80 | 41.17 | 6069.0 |
| 3 | **OURS: dinov3_s16 / mid / 1s_mid / loc_k32_b4_1024k** | Ours (local) | Yes | **84.97** | 96.47 | 60.28 | 97.04 | 76.65 | 84.52 | 93.75 | 41.17 | 772.7 |
| 4 | **OURS: dinov3_s16 / mid / 1s_mid / loc_k32_b4_full** | Ours (local) | Yes | **84.97** | 96.47 | 60.28 | 97.04 | 76.65 | 84.52 | 93.75 | 41.17 | 772.7 |
| 5 | SubspaceAD-G | Heavy SOTA | Yes | 84.88 | 96.55 | 60.82 | 98.07 | 78.48 | 84.93 | 91.22 | 1573.15 | 6020.0 |
| 6 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_fp32_full** | Ours (local) | Yes | **84.65** | 96.15 | 62.09 | 96.08 | 76.65 | 82.96 | 94.34 | 41.17 | 6323.7 |
| 7 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k** | Ours (local) | Yes | **84.62** | 96.12 | 61.83 | 96.04 | 76.63 | 82.93 | 94.30 | 41.17 | 803.7 |
| 8 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_full** | Ours (local) | Yes | **84.62** | 96.12 | 61.81 | 96.04 | 76.63 | 82.93 | 94.30 | 41.17 | 805.1 |
| 9 | **OURS: dinov3_s16 / mid / 3s_triad / loc_k32_fp32_full** | Ours (local) | Yes | **84.40** | 96.10 | 62.67 | 95.84 | 76.15 | 82.11 | 94.94 | 41.17 | 6516.9 |
| 10 | **OURS: dinov3_s16 / mid / 3s_triad / loc_k32_b4_1024k** | Ours (local) | Yes | **84.34** | 96.07 | 62.48 | 95.78 | 76.05 | 82.04 | 94.91 | 41.17 | 827.2 |
| 11 | **OURS: dinov3_s16 / mid / 3s_triad / loc_k32_b4_full** | Ours (local) | Yes | **84.33** | 96.07 | 62.46 | 95.77 | 76.05 | 82.03 | 94.92 | 41.17 | 829.7 |
| 12 | Comp-INT8 (256 KiB) | Main Paper | Yes | 84.23 | 96.25 | 60.63 | 95.86 | 75.96 | 82.88 | 93.84 | 124.58 | 249.3 |
| 13 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b4_512k** | Ours (local) | Yes | **84.20** | 95.98 | 61.34 | 95.67 | 75.66 | 82.74 | 94.19 | 41.17 | 417.5 |
| 14 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b3_256k** | Ours (local) | Yes | **83.54** | 95.67 | 61.16 | 95.53 | 76.03 | 80.97 | 93.63 | 41.17 | 254.4 |
| 15 | Comp-LDCT-GPTQ4 (64 KiB) | Main Paper | Yes | 82.97 | 95.95 | 61.88 | 95.81 | 73.66 | 81.32 | 93.94 | 124.58 | 64.0 |
| 16 | RAD | Heavy SOTA | Yes | 82.86 | 96.03 | 66.25 | 98.92 | 74.90 | 81.24 | 92.43 | 326.70 | 4132240.0 |
| 17 | **OURS: dinov3_s16 / mid / 3s_triad / loc_k4_b4_64k** | Ours (local) | Yes | **82.36** | 95.26 | 59.76 | 94.38 | 72.43 | 80.24 | 94.41 | 41.17 | 64.0 |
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

## 2. Paired Head-to-Head & Break-Even N (`OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b3_256k` vs 15 SOTA)
| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| LocalSubspaceAD-B | 86.33 | -2.79 | +3.38 | -3.39 | 3/0/3 | Always (M>=1) |
| SubspaceAD-G | 84.88 | -1.34 | +0.34 | -2.54 | 4/0/2 | Always (M>=1) |
| Comp-INT8 (256 KiB) | 84.23 | -0.68 | +0.52 | -0.32 | 3/0/3 | M<=16813 |
| Comp-LDCT-GPTQ4 (64 KiB) | 82.97 | +0.57 | -0.73 | -0.28 | 3/0/3 | M<=448 |
| RAD | 82.86 | +0.69 | -5.09 | -3.38 | 3/0/3 | Always (M>=1) |
| ProCon | 81.70 | +1.84 | -4.99 | -3.77 | 3/0/3 | Always (M>=1) |
| ADiT-S | 80.63 | +2.92 | -4.17 | -1.80 | 4/0/2 | M>=1 |
| ADiT-B | 80.39 | +3.15 | -6.15 | -1.98 | 4/0/2 | M>=1 |
| AnomalyDINO-S | 75.57 | +7.97 | +5.32 | -2.28 | 5/0/1 | Always (M>=1) |
| STFPM-MobileNetV2 | 62.19 | +21.36 | +23.27 | +7.84 | 6/0/0 | M>=58 |
| PatchCore WRN50 1% | 61.90 | +21.64 | +10.04 | -1.33 | 6/0/0 | Always (M>=1) |
| PatchCore-Edge | 50.65 | +32.89 | +24.36 | +2.86 | 6/0/0 | M>=7 |
| PaDiM-Edge | 49.69 | +33.86 | +23.91 | +5.34 | 6/0/0 | M>=19 |
| PatchCore-Lite | 42.11 | +41.43 | +27.09 | +8.81 | 6/0/0 | Larger |
| PaDiM-Lite | 33.38 | +50.16 | +32.76 | +19.31 | 6/0/0 | Larger |

## 3. Multi-SKU Total Footprint (MiB at M = 1, 50, 200, 1000)
| Method | Shared (MiB) | Class (KiB) | M=1 | M=50 | M=200 | M=1,000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LocalSubspaceAD-B | 124.58 | 92141.8 | 214.6 | 4623.7 | 18121.0 | 90106.8 |
| OURS: dinov3_s16 / mid / 1s_mid / loc_k32_fp32_full | 41.17 | 6069.0 | 47.1 | 337.5 | 1226.5 | 5967.9 |
| OURS: dinov3_s16 / mid / 1s_mid / loc_k32_b4_1024k | 41.17 | 772.7 | 41.9 | 78.9 | 192.1 | 795.7 |
| OURS: dinov3_s16 / mid / 1s_mid / loc_k32_b4_full | 41.17 | 772.7 | 41.9 | 78.9 | 192.1 | 795.7 |
| SubspaceAD-G | 1573.15 | 6020.0 | 1579.0 | 1867.1 | 2748.9 | 7452.1 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_fp32_full | 41.17 | 6323.7 | 47.4 | 349.9 | 1276.3 | 6216.6 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k | 41.17 | 803.7 | 42.0 | 80.4 | 198.1 | 826.0 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_full | 41.17 | 805.1 | 42.0 | 80.5 | 198.4 | 827.4 |
| OURS: dinov3_s16 / mid / 3s_triad / loc_k32_fp32_full | 41.17 | 6516.9 | 47.5 | 359.4 | 1314.0 | 6405.4 |
| OURS: dinov3_s16 / mid / 3s_triad / loc_k32_b4_1024k | 41.17 | 827.2 | 42.0 | 81.6 | 202.7 | 849.0 |
| OURS: dinov3_s16 / mid / 3s_triad / loc_k32_b4_full | 41.17 | 829.7 | 42.0 | 81.7 | 203.2 | 851.4 |
| Comp-INT8 (256 KiB) | 124.58 | 249.3 | 124.8 | 136.8 | 173.3 | 368.0 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b4_512k | 41.17 | 417.5 | 41.6 | 61.6 | 122.7 | 448.9 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b3_256k | 41.17 | 254.4 | 41.4 | 53.6 | 90.8 | 289.6 |
| Comp-LDCT-GPTQ4 (64 KiB) | 124.58 | 64.0 | 124.6 | 127.7 | 137.1 | 187.1 |
| RAD | 326.70 | 4132240.0 | 4362.1 | 202096.2 | 807404.8 | 4035717.3 |
| OURS: dinov3_s16 / mid / 3s_triad / loc_k4_b4_64k | 41.17 | 64.0 | 41.2 | 44.3 | 53.7 | 103.7 |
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
| `dinov3_cnxt_tiny::mid` | 0.471 | 0.294 | 0.641 |
| `dinov3_s16::mid` | 0.662 | 0.609 | 0.706 |
| `dinov3_t16_eupe::mid` | 0.511 | 0.344 | 0.620 |

## 5. 4/3/2-Bit LDCT-GPTQ Proposition 1 Telemetry
| Bit-Width | Evals | `% ||Δ||_2 < 1` | Max `||Δ||_2` | Prop. 1 Pass % | Mean Energy Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `4bit` | 1152 | 100.0% | 0.7205 | 100.0% | 1.061x |
| `3bit` | 144 | 98.5% | 1.1213 | 100.0% | 1.380x |
| `2bit` | 144 | 0.0% | 5.7705 | 100.0% | 2.387x |
