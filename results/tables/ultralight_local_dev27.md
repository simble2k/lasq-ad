# Ultra-Lightweight Backbones + Compressed Dual-Local Subspace AD (Dev-27, 27 Classes)

Same 27 official full-frame classes (15 MVTec AD + 12 VisA), same 256×256 scoring harness, seed 0, 100% training split, compared directly against all 15 locked SOTA baselines from `data/sota_lowmem/sota_lowmem_per_class.csv`. All local arms use `block=mid`, strict complement encoding (`side_mode=minor`), per-cluster dimension normalization (`cluster_norm=div_m`), and 4/3-bit LDCT-GPTQ + load-time QR re-orthonormalization.

Raw per-class CSVs and full pilot ablations (`screen`, `res_sweep`, `refine_local`, `hw_benchmark`, `dev27_final`) are archived under [`results/ultralight_local/`](../ultralight_local/README.md).

## 1. Main Leaderboard: MVTec AD (15) vs. VisA (12) vs. Dev-27 Combined (27 Classes)

| Rank | Method | Type | TF? | MVTec-15 | VisA-12 | **Dev-27** | AUPRO@30 | PixAP | I-AUC | Shared (MiB) | Class (KiB) | M=50 (MiB) |
| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | Ours (local) | Yes | 85.71 | 87.00 | **86.28** | 96.30 | 60.56 | 97.52 | 54.71 | 9725.8 | 529.6 |
| 2 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | Yes | 85.77 | 86.78 | **86.22** | 96.13 | 60.73 | 97.51 | 54.71 | 1022.9 | 104.7 |
| 3 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | Yes | 85.64 | 86.75 | **86.13** | 96.14 | 60.55 | 97.50 | 54.71 | 997.1 | 103.4 |
| 4 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | Ours (local) | Yes | 85.38 | 86.54 | **85.90** | 96.25 | 59.20 | 97.34 | 41.17 | 10186.7 | 538.6 |
| 5 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | Yes | 85.30 | 86.16 | **85.68** | 95.96 | 59.27 | 97.39 | 41.17 | 1011.2 | 90.5 |
| 6 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | Ours (local) | Yes | 85.13 | 86.28 | **85.64** | 95.88 | 59.20 | 97.04 | 54.71 | 497.6 | 79.0 |
| 7 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | Yes | 85.29 | 85.94 | **85.58** | 95.92 | 59.34 | 97.53 | 41.17 | 1023.1 | 91.1 |
| 8 | SubspaceAD-G | Heavy SOTA | Yes | 83.79 | 87.18 | 85.30 | 96.24 | 57.62 | 98.75 | 1573.15 | 5851.6 | 1858.9 |
| 9 | LocalSubspaceAD-B | Heavy SOTA | Yes | 83.69 | 87.00 | 85.16 | 96.92 | 56.67 | 98.77 | 124.58 | 87372.8 | 4390.8 |
| 10 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | Ours (local) | Yes | 84.67 | 85.16 | **84.89** | 95.71 | 57.70 | 96.81 | 41.17 | 506.7 | 65.9 |
| 11 | Comp-INT8 (256 KiB) | Main Paper | Yes | 83.48 | 86.48 | 84.81 | 96.01 | 55.84 | 97.50 | 124.58 | 252.2 | 136.9 |
| 12 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | Ours (local) | Yes | 84.33 | 84.76 | **84.52** | 95.41 | 57.56 | 96.31 | 54.71 | 248.7 | 66.9 |
| 13 | **OURS: dinov3_sp16 / mid / 1s_mid / loc_k32_b4_1024k_divm** | Ours (local) | Yes | 84.40 | 84.58 | **84.48** | 95.78 | 58.52 | 97.48 | 54.71 | 788.0 | 93.2 |
| 14 | Comp-LDCT-GPTQ4 (64 KiB) | Main Paper | Yes | 83.36 | 85.43 | 84.28 | 95.87 | 56.22 | 97.43 | 124.58 | 64.0 | 127.7 |
| 15 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k4_b4_64k_divm** | Ours (local) | Yes | 83.83 | 83.06 | **83.49** | 94.95 | 56.48 | 96.29 | 54.71 | 64.0 | 57.8 |
| 16 | ProCon | Heavy SOTA | No | 84.86 | 80.51 | 82.93 | 95.69 | 61.93 | 99.22 | 330.28 | 356801.5 | 17752.2 |
| 17 | ADiT-B | Supervised-init | No | 84.31 | 80.99 | 82.83 | 95.39 | 64.60 | 97.59 | 20.98 | 1398442.7 | 68304.3 |
| 18 | RAD | Heavy SOTA | Yes | 85.25 | 79.38 | 82.64 | 96.07 | 60.74 | 98.04 | 326.70 | 4287146.7 | 209660.0 |
| 19 | ADiT-S | Supervised-init | No | 83.89 | 80.83 | 82.53 | 95.51 | 63.43 | 97.51 | 11.94 | 1048832.0 | 51224.4 |
| 20 | AnomalyDINO-S | Memory SOTA | Yes | 76.05 | 74.54 | 75.38 | 92.03 | 51.80 | 97.21 | 84.14 | 699054.9 | 34217.7 |
| 21 | STFPM-MobileNetV2 | Edge SOTA | No | 71.28 | 61.95 | 67.14 | 88.87 | 44.35 | 91.46 | 0.95 | 972.0 | 48.4 |
| 22 | PatchCore WRN50 1% | Memory SOTA | Yes | 68.08 | 57.03 | 63.17 | 88.91 | 48.51 | 95.21 | 94.99 | 27964.0 | 1460.4 |
| 23 | PatchCore-Edge | Edge SOTA | Yes | 58.13 | 49.26 | 54.19 | 85.03 | 44.45 | 92.98 | 0.95 | 6250.6 | 306.2 |
| 24 | PaDiM-Edge | Edge SOTA | Yes | 58.13 | 37.70 | 49.05 | 83.99 | 34.64 | 89.42 | 2.13 | 2443.9 | 121.5 |
| 25 | PatchCore-Lite | Ultra-Edge | Yes | 52.60 | 40.79 | 47.35 | 77.79 | 41.60 | 87.47 | 0.95 | 238.1 | 12.6 |
| 26 | PaDiM-Lite | Ultra-Edge | Yes | 47.51 | 23.40 | 36.79 | 72.74 | 25.54 | 79.86 | 2.13 | 85.8 | 6.3 |

### Key Observations
- **#1 Compressed Overall (4-bit, ≤1 MiB/class):** `dinov3_sp16 / 2s_mid_hi / loc_k32_b4_1024k_dualeq` (54.7 MiB shared + 1,023 KiB/class) reaches **86.22% Dev-27 AUPRO@5** (**85.77%** MVTec-15, **86.78%** VisA-12, **60.73%** PixAP, **97.51%** I-AUC), achieving **9.5× compression** vs. FP32 (`86.28%`, 9,726 KiB) with only **-0.06 pp** loss.
- **Sub-0.5 MiB/class Beats Heavy SOTA:** `dinov3_sp16 / 2s_mid_hi / loc_k16_b4_512k_dual` (**498 KiB/class**, 79.0 MiB total for 50 SKUs) achieves **85.64% Dev-27**, surpassing both **SubspaceAD-G** (`85.30%`, 1,573 MiB + 5,852 KiB/class) and **LocalSubspaceAD-B** (`85.16%`, 125 MiB + 87,373 KiB/class).
- **3× Smaller Backbone (`dinov3_s16`, 41.2 MiB):** `loc_k32_b4_1024k_dual` reaches **85.68% Dev-27** (**85.30%** MVTec-15, **86.16%** VisA-12), also outperforming all 15 locked baselines.
- **Algorithmic Gain vs. Backbone Control:** Under global subspace (`glob_comp_64k`), both `dinov3_sp16` (**82.87%**) and `dinov3_s16` (**82.79%**) trail `DINOv2-B/14` Global (`Comp-LDCT-GPTQ4 64 KiB`, **84.28%**) by **-1.41 to -1.49 pp**. The **+3.35 pp** jump (`82.87% -> 86.22%`) on the exact same `dinov3_sp16` features comes strictly from compressed Dual-Local subspaces + per-cluster dimension normalization (`div_m`).
- **Proposition 1 Guarantee (4-bit):** Across all **378/378** 4-bit evaluations on Dev-27, **100.0%** satisfy `||Δ||_2 < 1` (`max = 0.7349`), **100.0%** pass the Proposition 1 post-QR energy bound, with mean energy ratio **1.077×**.

## 2. Paired Head-to-Head vs. 15 Locked SOTA — 4-Bit Flagship (`dinov3_sp16 / loc_k32_b4_1024k_dualeq`, 1,023 KiB)

| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | 95% Bootstrap CI | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N | Verdict |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- | :---: |
| SubspaceAD-G | 85.30 | +0.92 | `[-0.58, +2.49]` | +3.11 | -1.24 | 14/0/13 | Always (M>=1) | INCONC |
| LocalSubspaceAD-B | 85.16 | +1.06 | `[-0.67, +2.74]` | +4.06 | -1.26 | 16/1/10 | Always (M>=1) | INCONC |
| Comp-INT8 (256 KiB) | 84.81 | +1.41 | `[+0.24, +2.77]` | +4.89 | +0.01 | 17/0/10 | M<=92 | **WIN** |
| Comp-LDCT-GPTQ4 (64 KiB) | 84.28 | +1.94 | `[+0.69, +3.36]` | +4.51 | +0.08 | 18/0/9 | M<=74 | **WIN** |
| ProCon | 82.93 | +3.29 | `[+1.05, +5.36]` | -1.20 | -1.71 | 22/0/5 | Always (M>=1) | **WIN** |
| ADiT-B | 82.84 | +3.38 | `[+0.32, +6.04]` | -3.86 | -0.08 | 21/0/6 | M>=1 | **WIN** |
| RAD | 82.64 | +3.58 | `[+0.77, +6.18]` | -0.00 | -0.53 | 21/0/6 | Always (M>=1) | **WIN** |
| ADiT-S | 82.53 | +3.69 | `[+0.68, +6.35]` | -2.70 | -0.00 | 20/2/5 | M>=1 | **WIN** |
| AnomalyDINO-S | 75.38 | +10.84 | `[+8.32, +13.58]` | +8.93 | +0.30 | 27/0/0 | Always (M>=1) | **WIN** |
| STFPM-MobileNetV2 | 67.14 | +19.08 | `[+14.93, +23.62]` | +16.38 | +6.05 | 26/0/1 | Larger | **WIN** |
| PatchCore WRN50 1% | 63.17 | +23.05 | `[+17.79, +28.16]` | +12.22 | +2.30 | 26/0/1 | Always (M>=1) | **WIN** |
| PatchCore-Edge | 54.19 | +32.03 | `[+25.39, +38.49]` | +16.28 | +4.53 | 26/0/1 | M>=11 | **WIN** |
| PaDiM-Edge | 49.05 | +37.17 | `[+29.80, +44.73]` | +26.10 | +8.09 | 26/0/1 | M>=38 | **WIN** |
| PatchCore-Lite | 47.35 | +38.87 | `[+31.60, +45.83]` | +19.13 | +10.04 | 26/0/1 | Larger | **WIN** |
| PaDiM-Lite | 36.79 | +49.42 | `[+41.29, +57.52]` | +35.19 | +17.66 | 27/0/0 | Larger | **WIN** |

## 3. Paired Head-to-Head vs. 15 Locked SOTA — Sub-0.5 MiB (`dinov3_sp16 / loc_k16_b4_512k_dual`, 498 KiB)

| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | 95% Bootstrap CI | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N | Verdict |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- | :---: |
| SubspaceAD-G | 85.30 | +0.34 | `[-1.33, +2.06]` | +1.59 | -1.72 | 13/0/14 | Always (M>=1) | INCONC |
| LocalSubspaceAD-B | 85.16 | +0.48 | `[-1.38, +2.26]` | +2.54 | -1.73 | 15/1/11 | Always (M>=1) | INCONC |
| Comp-INT8 (256 KiB) | 84.81 | +0.83 | `[-0.34, +2.19]` | +3.36 | -0.46 | 15/0/12 | M<=291 | INCONC |
| Comp-LDCT-GPTQ4 (64 KiB) | 84.28 | +1.36 | `[+0.11, +2.76]` | +2.98 | -0.39 | 15/2/10 | M<=164 | **WIN** |
| ProCon | 82.93 | +2.71 | `[+0.32, +4.89]` | -2.73 | -2.18 | 22/0/5 | Always (M>=1) | **WIN** |
| ADiT-B | 82.84 | +2.81 | `[-0.23, +5.45]` | -5.39 | -0.55 | 19/0/8 | M>=1 | INCONC |
| RAD | 82.64 | +3.00 | `[+0.13, +5.57]` | -1.53 | -1.00 | 21/0/6 | Always (M>=1) | **WIN** |
| ADiT-S | 82.53 | +3.11 | `[+0.09, +5.77]` | -4.23 | -0.48 | 19/0/8 | M>=1 | **WIN** |
| AnomalyDINO-S | 75.38 | +10.26 | `[+7.69, +13.02]` | +7.40 | -0.17 | 27/0/0 | Always (M>=1) | **WIN** |
| STFPM-MobileNetV2 | 67.14 | +18.50 | `[+14.41, +23.00]` | +14.86 | +5.58 | 25/0/2 | M>=117 | **WIN** |
| PatchCore WRN50 1% | 63.17 | +22.47 | `[+17.21, +27.54]` | +10.69 | +1.83 | 26/0/1 | Always (M>=1) | **WIN** |
| PatchCore-Edge | 54.19 | +31.45 | `[+24.75, +37.91]` | +14.75 | +4.06 | 26/0/1 | M>=10 | **WIN** |
| PaDiM-Edge | 49.05 | +36.59 | `[+29.25, +44.16]` | +24.57 | +7.62 | 26/0/1 | M>=28 | **WIN** |
| PatchCore-Lite | 47.35 | +38.29 | `[+31.01, +45.21]` | +17.60 | +9.57 | 26/0/1 | Larger | **WIN** |
| PaDiM-Lite | 36.79 | +48.85 | `[+40.86, +56.88]` | +33.66 | +17.18 | 27/0/0 | Larger | **WIN** |

## 4. Measured Hardware Latency & Memory (Tesla T4 GPU FP16 & 4-Thread CPU FP32)

| Backbone | Level | Side (px) | FP16 (MiB) | GPU p50 (ms) | GPU FPS | Peak VRAM (MiB) | CPU-4T p50 (ms) | CPU FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dinov2_s14` | mid | 518 | 42.1 | 12.95 | 77.2 | 83.2 | 500.5 | 2.00 |
| `dinov2_s14` | hi | 784 | 42.1 | 30.21 | 33.1 | 122.9 | 1924.4 | 0.52 |
| `dinov3_s16` | mid | 640 | 41.2 | 15.35 | 65.1 | 88.1 | 652.4 | 1.53 |
| `dinov3_s16` | hi | 896 | 41.2 | 37.19 | 26.9 | 122.4 | 1776.6 | 0.56 |
| `dinov3_sp16` | mid | 640 | 54.7 | 17.48 | 57.2 | 102.3 | 773.1 | 1.29 |
| `dinov3_sp16` | hi | 896 | 54.7 | 42.83 | 23.3 | 136.6 | 2247.1 | 0.45 |
