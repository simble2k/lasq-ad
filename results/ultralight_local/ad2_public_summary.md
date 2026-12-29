# Ultra-Lightweight Local Subspace AD — `ad2_public` Summary
- Wall time: **47.06 min** | Rows: **216** | Classes (8): `mvtec_ad2/can, mvtec_ad2/fabric, mvtec_ad2/fruit_jelly, mvtec_ad2/rice, mvtec_ad2/sheet_metal, mvtec_ad2/vial, mvtec_ad2/wallplugs, mvtec_ad2/walnuts`
- Matched locked baselines: **10** (from `data/holdouts/stage4_ad2_public.csv + data/external/stage8_external_frozen_table8.csv`)

## 1. Unified MVTec AD 2 Public Leaderboard (10 Locked Baselines)
| Rank | Method | Type | TF? | AUPRO@5 | AUPRO@30 | PixAP | I-AUC | Hard-2 | Med-2 | Easy-2 | Shared (MiB) | Class (KiB) |
| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | Ours (local) | Yes | **45.59** | 69.98 | 26.46 | 72.00 | - | - | - | 54.71 | 480.6 |
| 2 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | Yes | **45.23** | 69.44 | 27.18 | 72.20 | - | - | - | 54.71 | 959.8 |
| 3 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | Yes | **45.21** | 69.28 | 27.27 | 72.10 | - | - | - | 54.71 | 1020.4 |
| 4 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | Yes | **45.15** | 66.72 | 24.93 | 69.99 | - | - | - | 41.17 | 1022.7 |
| 5 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | Ours (local) | Yes | **45.06** | 69.57 | 25.62 | 73.01 | - | - | - | 54.71 | 239.0 |
| 6 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | Yes | **44.95** | 66.89 | 25.07 | 69.84 | - | - | - | 41.17 | 985.1 |
| 7 | Full Mahalanobis LW (DINOv2-B) | Locked AD2 (FP32) | Yes | 44.88 | 69.07 | 23.70 | 69.41 | - | - | - | 124.58 | 1156.9 |
| 8 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | Ours (local) | Yes | **44.59** | 67.11 | 23.51 | 71.80 | - | - | - | 41.17 | 494.7 |
| 9 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / glob_comp_64k** | Ours (global) | Yes | **44.57** | 68.39 | 22.97 | 71.74 | - | - | - | 54.71 | 40.8 |
| 10 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | Ours (local) | Yes | **44.28** | 68.46 | 26.49 | 70.81 | - | - | - | 54.71 | 9311.4 |
| 11 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | Ours (local) | Yes | **44.09** | 67.02 | 22.77 | 71.89 | - | - | - | 41.17 | 247.8 |
| 12 | Single-784 Comp-GPTQ4 64K (DINOv2-B) | Locked AD2 (64K) | Yes | 43.62 | 66.91 | 24.56 | 69.90 | - | - | - | 124.58 | 63.6 |
| 13 | PCA-FP16 Full (DINOv2-B) | Locked AD2 (FP16) | Yes | 42.94 | 66.07 | 24.96 | 70.07 | - | - | - | 124.58 | 1763.8 |
| 14 | Comp-INT8 Full (DINOv2-B) | Locked AD2 (INT8) | Yes | 42.91 | 66.07 | 24.93 | 70.06 | - | - | - | 124.58 | 276.2 |
| 15 | Comp-LDCT-GPTQ4 256K (DINOv2-B) | Main Paper | Yes | 42.90 | 66.20 | 24.91 | 69.88 | - | - | - | 124.58 | 140.3 |
| 16 | Comp-INT8 256K (DINOv2-B) | Main Paper | Yes | 42.50 | 65.73 | 25.19 | 69.79 | - | - | - | 124.58 | 248.9 |
| 17 | RP-PCA FP16 256K (DINOv2-B) | Locked AD2 (Base) | Yes | 42.10 | 66.65 | 23.37 | 69.93 | - | - | - | 124.58 | 109.5 |
| 18 | Comp-LDCT-GPTQ4 64K (DINOv2-B) | Main Paper | Yes | 40.13 | 64.22 | 26.99 | 70.54 | - | - | - | 124.58 | 64.0 |
| 19 | Coreset-INT8 256K (DINOv2-B) | Locked AD2 (Base) | Yes | 39.65 | 62.55 | 17.95 | 64.59 | - | - | - | 124.58 | 255.4 |
| 20 | Coreset-PQ K64 256K (DINOv2-B) | Locked AD2 (Base) | Yes | 38.60 | 62.51 | 15.79 | 62.21 | - | - | - | 124.58 | 256.0 |

### MVTec AD 2 Public Per-Class AUPRO@5 Breakdown
| Rank | Method | can | fabric | fruit_jelly | rice | sheet_metal | vial | wallplugs | walnuts | Mean |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | 17.10 | 56.30 | 64.34 | 58.91 | 32.78 | 73.55 | 15.72 | 46.01 | **45.59** |
| 2 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | 17.05 | 54.90 | 65.63 | 57.40 | 33.15 | 74.51 | 14.15 | 45.03 | **45.23** |
| 3 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | 19.35 | 53.57 | 63.12 | 54.73 | 33.60 | 75.55 | 14.64 | 47.13 | **45.21** |
| 4 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | 14.72 | 54.36 | 63.07 | 59.72 | 29.77 | 75.12 | 15.91 | 48.53 | **45.15** |
| 5 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | 16.95 | 55.49 | 61.74 | 56.30 | 32.66 | 74.52 | 14.80 | 48.01 | **45.06** |
| 6 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | 14.72 | 51.25 | 65.78 | 58.97 | 29.18 | 74.78 | 16.01 | 48.90 | **44.95** |
| 7 | Full Mahalanobis LW (DINOv2-B) | 15.01 | 66.50 | 51.39 | 60.38 | 37.98 | 74.94 | 4.71 | 48.14 | 44.88 |
| 8 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | 12.64 | 51.02 | 64.87 | 57.69 | 29.79 | 74.87 | 16.06 | 49.74 | **44.59** |
| 9 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / glob_comp_64k** | 27.41 | 53.21 | 57.77 | 54.15 | 31.14 | 71.42 | 14.29 | 47.21 | **44.57** |
| 10 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | 18.43 | 54.50 | 66.29 | 58.34 | 29.78 | 69.54 | 13.80 | 43.61 | **44.28** |
| 11 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | 12.97 | 49.38 | 62.58 | 58.40 | 30.02 | 74.89 | 16.17 | 48.35 | **44.09** |
| 12 | Single-784 Comp-GPTQ4 64K (DINOv2-B) | 14.03 | 63.28 | 56.03 | 57.33 | 37.02 | 73.05 | 2.15 | 46.09 | 43.62 |
| 13 | PCA-FP16 Full (DINOv2-B) | 13.85 | 61.29 | 52.92 | 59.80 | 35.48 | 76.31 | 1.87 | 41.99 | 42.94 |
| 14 | Comp-INT8 Full (DINOv2-B) | 13.67 | 61.18 | 52.92 | 59.76 | 35.52 | 76.32 | 1.86 | 42.08 | 42.91 |
| 15 | Comp-LDCT-GPTQ4 256K (DINOv2-B) | 13.83 | 61.45 | 52.52 | 59.56 | 35.74 | 76.15 | 1.96 | 42.00 | 42.90 |
| 16 | Comp-INT8 256K (DINOv2-B) | 13.67 | 60.19 | 53.98 | 59.39 | 34.74 | 75.65 | 1.85 | 40.54 | 42.50 |
| 17 | RP-PCA FP16 256K (DINOv2-B) | 7.06 | 63.01 | 50.25 | 58.91 | 35.90 | 74.32 | 4.33 | 43.03 | 42.10 |
| 18 | Comp-LDCT-GPTQ4 64K (DINOv2-B) | 9.11 | 55.73 | 54.86 | 57.21 | 31.00 | 74.63 | 1.61 | 36.87 | 40.13 |
| 19 | Coreset-INT8 256K (DINOv2-B) | 1.95 | 62.59 | 40.03 | 50.02 | 42.42 | 65.45 | 18.45 | 36.27 | 39.65 |
| 20 | Coreset-PQ K64 256K (DINOv2-B) | 13.72 | 70.75 | 20.30 | 58.28 | 42.81 | 46.44 | 14.58 | 41.95 | 38.60 |

## 2. Paired Head-to-Head & Break-Even N — Best Overall (`OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual` vs 10 Locked AD2 Baselines)
| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | 95% CI | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- |
| Full Mahalanobis LW (DINOv2-B) | 44.88 | +0.71 | [-4.04, +5.64] | +2.76 | +2.59 | 3/0/5 | Always (M>=1) |
| Single-784 Comp-GPTQ4 64K (DINOv2-B) | 43.62 | +1.97 | [-2.03, +6.22] | +1.90 | +2.10 | 5/1/2 | M<=171 |
| PCA-FP16 Full (DINOv2-B) | 42.94 | +2.65 | [-1.48, +7.10] | +1.50 | +1.93 | 4/0/4 | Always (M>=1) |
| Comp-INT8 Full (DINOv2-B) | 42.91 | +2.67 | [-1.47, +7.13] | +1.52 | +1.94 | 4/0/4 | M<=350 |
| Comp-LDCT-GPTQ4 256K (DINOv2-B) | 42.90 | +2.69 | [-1.47, +7.24] | +1.55 | +2.12 | 4/0/4 | M<=210 |
| Comp-INT8 256K (DINOv2-B) | 42.50 | +3.09 | [-0.75, +7.24] | +1.27 | +2.21 | 4/0/4 | M<=308 |
| RP-PCA FP16 256K (DINOv2-B) | 42.10 | +3.49 | [-1.15, +8.19] | +3.08 | +2.07 | 4/1/3 | M<=192 |
| Comp-LDCT-GPTQ4 64K (DINOv2-B) | 40.13 | +5.46 | [+2.23, +8.92] | -0.53 | +1.45 | 7/0/1 | M<=171 |
| Coreset-INT8 256K (DINOv2-B) | 39.65 | +5.94 | [-1.48, +12.97] | +8.51 | +7.40 | 5/0/3 | M<=317 |
| Coreset-PQ K64 256K (DINOv2-B) | 38.60 | +6.99 | [-4.45, +19.22] | +10.66 | +9.79 | 6/0/2 | M<=318 |

### 2b. Paired Head-to-Head & Break-Even N — Best ≤256 KiB (`OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual` vs 10 Locked AD2 Baselines)
| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | 95% CI | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- |
| Full Mahalanobis LW (DINOv2-B) | 44.88 | +0.18 | [-4.38, +4.74] | +1.92 | +3.61 | 3/0/5 | Always (M>=1) |
| Single-784 Comp-GPTQ4 64K (DINOv2-B) | 43.62 | +1.43 | [-2.36, +5.37] | +1.06 | +3.11 | 5/0/3 | M<=407 |
| PCA-FP16 Full (DINOv2-B) | 42.94 | +2.12 | [-1.87, +6.51] | +0.66 | +2.94 | 4/0/4 | Always (M>=1) |
| Comp-INT8 Full (DINOv2-B) | 42.91 | +2.14 | [-1.85, +6.50] | +0.69 | +2.96 | 4/0/4 | Always (M>=1) |
| Comp-LDCT-GPTQ4 256K (DINOv2-B) | 42.90 | +2.16 | [-1.89, +6.52] | +0.71 | +3.13 | 4/0/4 | M<=724 |
| Comp-INT8 256K (DINOv2-B) | 42.50 | +2.56 | [-1.25, +6.75] | +0.43 | +3.22 | 4/0/4 | Always (M>=1) |
| RP-PCA FP16 256K (DINOv2-B) | 42.10 | +2.96 | [-1.64, +7.51] | +2.25 | +3.08 | 5/0/3 | M<=552 |
| Comp-LDCT-GPTQ4 64K (DINOv2-B) | 40.13 | +4.93 | [+1.61, +8.61] | -1.37 | +2.47 | 5/0/3 | M<=408 |
| Coreset-INT8 256K (DINOv2-B) | 39.65 | +5.41 | [-2.04, +12.26] | +7.67 | +8.42 | 5/0/3 | Always (M>=1) |
| Coreset-PQ K64 256K (DINOv2-B) | 38.60 | +6.45 | [-4.77, +18.67] | +9.82 | +10.81 | 5/0/3 | Always (M>=1) |

## 3. Multi-SKU Total Footprint (MiB at M = 1, 50, 200, 1000)
| Method | Shared (MiB) | Class (KiB) | M=1 | M=50 | M=200 | M=1,000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual | 54.71 | 480.6 | 55.2 | 78.2 | 148.6 | 524.0 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual | 54.71 | 959.8 | 55.6 | 101.6 | 242.2 | 992.0 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq | 54.71 | 1020.4 | 55.7 | 104.5 | 254.0 | 1051.2 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq | 41.17 | 1022.7 | 42.2 | 91.1 | 240.9 | 1039.9 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual | 54.71 | 239.0 | 54.9 | 66.4 | 101.4 | 288.1 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual | 41.17 | 985.1 | 42.1 | 89.3 | 233.6 | 1003.2 |
| Full Mahalanobis LW (DINOv2-B) | 124.58 | 1156.9 | 125.7 | 181.1 | 350.5 | 1254.4 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual | 41.17 | 494.7 | 41.6 | 65.3 | 137.8 | 524.3 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / glob_comp_64k | 54.71 | 40.8 | 54.8 | 56.7 | 62.7 | 94.5 |
| OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual | 54.71 | 9311.4 | 63.8 | 509.4 | 1873.3 | 9147.9 |
| OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual | 41.17 | 247.8 | 41.4 | 53.3 | 89.6 | 283.1 |
| Single-784 Comp-GPTQ4 64K (DINOv2-B) | 124.58 | 63.6 | 124.6 | 127.7 | 137.0 | 186.7 |
| PCA-FP16 Full (DINOv2-B) | 124.58 | 1763.8 | 126.3 | 210.7 | 469.1 | 1847.0 |
| Comp-INT8 Full (DINOv2-B) | 124.58 | 276.2 | 124.8 | 138.1 | 178.5 | 394.3 |
| Comp-LDCT-GPTQ4 256K (DINOv2-B) | 124.58 | 140.3 | 124.7 | 131.4 | 152.0 | 261.6 |
| Comp-INT8 256K (DINOv2-B) | 124.58 | 248.9 | 124.8 | 136.7 | 173.2 | 367.6 |
| RP-PCA FP16 256K (DINOv2-B) | 124.58 | 109.5 | 124.7 | 129.9 | 146.0 | 231.5 |
| Comp-LDCT-GPTQ4 64K (DINOv2-B) | 124.58 | 64.0 | 124.6 | 127.7 | 137.1 | 187.1 |
| Coreset-INT8 256K (DINOv2-B) | 124.58 | 255.4 | 124.8 | 137.1 | 174.5 | 374.0 |
| Coreset-PQ K64 256K (DINOv2-B) | 124.58 | 256.0 | 124.8 | 137.1 | 174.6 | 374.6 |

## 4. Spectrum Audit (`k_top / D` at 99% Variance)
| Backbone :: Block Mode | Mean `k_top/D` | Min | Max |
| :--- | ---: | ---: | ---: |
| `dinov2_s14::mid` | 0.786 | 0.729 | 0.815 |
| `dinov3_s16::mid` | 0.665 | 0.582 | 0.702 |
| `dinov3_sp16::mid` | 0.724 | 0.665 | 0.773 |

## 5. 4/3/2-Bit LDCT-GPTQ Proposition 1 Telemetry
| Bit-Width | Evals | `% ||Δ||_2 < 1` | Max `||Δ||_2` | Prop. 1 Pass % | Mean Energy Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `4bit` | 168 | 100.0% | 0.7039 | 100.0% | 1.074x |
| `3bit` | 24 | 96.3% | 1.1541 | 100.0% | 1.406x |
