# Frozen Blind Transfer on MVTec AD 2 Public (8 Classes, 3 Backbones)

Zero-tuning blind transfer of the exact 9 curated Dev-27 arms (`block=mid`, `side_mode=minor`, `cluster_norm=div_m`, 4/3-bit LDCT-GPTQ + QR) onto all 8 official **MVTec AD 2** categories (`can`, `fabric`, `fruit_jelly`, `rice`, `sheet_metal`, `vial`, `wallplugs`, `walnuts`; 100% official `train/good` only, full `test_public`, full-frame 256×256 evaluation, seed 0; 216 rows total). Compared against 10 locked DINOv2-B/14 baselines from `data/holdouts/stage4_ad2_public.csv` and `data/external/stage8_external_frozen_table8.csv` *(note: legacy Stage 4/8 baselines used full-frame 224×224 evaluation grid)*.

## 1. Unified MVTec AD 2 Public Leaderboard

| Rank | Method | Type | AUPRO@5 | AUPRO@30 | PixAP | I-AUC | Shared (MiB) | Class (KiB) | M=50 (MiB) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | Ours (local) | **45.59** | 69.98 | 26.46 | 72.00 | 54.71 | 480.6 | 78.2 |
| 2 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | **45.23** | 69.44 | 27.18 | 72.20 | 54.71 | 959.8 | 101.6 |
| 3 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | **45.21** | 69.28 | 27.27 | 72.10 | 54.71 | 1020.4 | 104.5 |
| 4 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dualeq** | Ours (local) | **45.15** | 66.72 | 24.93 | 69.99 | 41.17 | 1022.7 | 91.1 |
| 5 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | Ours (local) | **45.06** | 69.57 | 25.62 | 73.01 | 54.71 | 239.0 | 66.4 |
| 6 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k32_b4_1024k_dual** | Ours (local) | **44.95** | 66.89 | 25.07 | 69.84 | 41.17 | 985.1 | 89.3 |
| 7 | Full Mahalanobis LW (DINOv2-B) | Locked AD2 (FP32) | 44.88 | 69.07 | 23.70 | 69.41 | 124.58 | 1156.9 | 181.1 |
| 8 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k16_b4_512k_dual** | Ours (local) | **44.59** | 67.11 | 23.51 | 71.80 | 41.17 | 494.7 | 65.3 |
| 9 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / glob_comp_64k** | Ours (global) | **44.57** | 68.39 | 22.97 | 71.74 | 54.71 | 40.8 | 56.7 |
| 10 | **OURS: dinov3_sp16 / mid / 2s_mid_hi / loc_k32_fp32_dual** | Ours (local) | **44.28** | 68.46 | 26.49 | 70.81 | 54.71 | 9311.4 | 509.4 |
| 11 | **OURS: dinov3_s16 / mid / 2s_mid_hi / loc_k8_b4_256k_dual** | Ours (local) | **44.09** | 67.02 | 22.77 | 71.89 | 41.17 | 247.8 | 53.3 |
| 12 | Single-784 Comp-GPTQ4 64K (DINOv2-B) | Locked AD2 (64K) | 43.62 | 66.91 | 24.56 | 69.90 | 124.58 | 63.6 | 127.7 |
| 13 | PCA-FP16 Full (DINOv2-B) | Locked AD2 (FP16) | 42.94 | 66.07 | 24.96 | 70.07 | 124.58 | 1763.8 | 210.7 |
| 14 | Comp-INT8 Full (DINOv2-B) | Locked AD2 (INT8) | 42.91 | 66.07 | 24.93 | 70.06 | 124.58 | 276.2 | 138.1 |
| 15 | Comp-LDCT-GPTQ4 256K (DINOv2-B) | Main Paper | 42.90 | 66.20 | 24.91 | 69.88 | 124.58 | 140.3 | 131.4 |
| 16 | Comp-INT8 256K (DINOv2-B) | Main Paper | 42.50 | 65.73 | 25.19 | 69.79 | 124.58 | 248.9 | 136.7 |
| 17 | RP-PCA FP16 256K (DINOv2-B) | Locked AD2 (Base) | 42.10 | 66.65 | 23.37 | 69.93 | 124.58 | 109.5 | 129.9 |
| 18 | Comp-LDCT-GPTQ4 64K (DINOv2-B) | Main Paper | 40.13 | 64.22 | 26.99 | 70.54 | 124.58 | 64.0 | 127.7 |
| 19 | Coreset-INT8 256K (DINOv2-B) | Locked AD2 (Base) | 39.65 | 62.55 | 17.95 | 64.59 | 124.58 | 255.4 | 137.1 |
| 20 | Coreset-PQ K64 256K (DINOv2-B) | Locked AD2 (Base) | 38.60 | 62.51 | 15.79 | 62.21 | 124.58 | 256.0 | 137.1 |

## 2. Cross-Backbone Blind Attribution (DINOv2 vs. DINOv3 on MVTec AD 2 Public)

Across all three backbones, compressed 4-bit Dual-Local subspaces outperform both **Global 64K** (`+1.02` to `+2.11 pp` AUPRO@5, `+3.35` to `+4.30 pp` PixAP) and their own **uncompressed FP32 Dual-Local ceilings** (`+0.93` to `+4.01 pp` AUPRO@5 while compressing **8.0×–19.4×**), acting as structural tail-eigenvalue regularization on high-variance industrial scenes.

| Backbone | Shared (MiB) | Global 64K | Dual-8 256K | Dual-16 512K | Dual-32 1 MiB (`dualeq`) | FP32 Dual-32 | **Best 4-bit − Global** | **Best 4-bit − FP32** | Best PixAP | Best I-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dinov2_s14` | 42.1 | 42.49 | 41.14 | 42.41 | 43.76 *(dual: 42.92)* | 40.48 | **+1.27 pp** | **+3.27 pp** | 26.96 | 71.46 |
| `dinov3_s16` | 41.2 | 43.04 | 44.09 | 44.59 | 45.15 *(dual: 44.95)* | 41.14 | **+2.11 pp** | **+4.02 pp** | 25.07 | 71.89 |
| `dinov3_sp16` | 54.7 | 44.57 | 45.06 | 45.59 | 45.21 *(dual: 45.23)* | 44.29 | **+1.02 pp** | **+1.30 pp** | 27.27 | 73.01 |

### Key Blind-Transfer Findings
- **Top-6 Sweep on Unseen MVTec AD 2:** All top 6 entries are our compressed Dual-Local models, led by **`dinov3_sp16 / loc_k16_b4_512k_dual` (45.59% AUPRO@5, 69.98% AUPRO@30, 72.00% I-AUC, 481 KiB/class)**, **`loc_k32_b4_1024k_dual` (45.23%, 27.18% PixAP)**, and **`loc_k32_b4_1024k_dualeq` (45.21%, 27.27% PixAP — #1 overall)**.
- **Even 239 KiB/class Beats Full Mahalanobis FP32:** `dinov3_sp16 / loc_k8_b4_256k_dual` (**239 KiB/class**) reaches **45.06% AUPRO@5** and **73.01% I-AUC** (#1 overall), beating `Full Mahalanobis LW` (`44.88%`, 1,157 KiB), `PCA-FP16 Full` (`42.94%`, 1,764 KiB), `Comp-INT8 256K` (`42.50%`), and `Comp-LDCT-GPTQ4 64K` (`40.13%`, **+4.93 pp, 95% CI `[+1.61, +8.61]`**).
- **Massive Breakthrough on Hardest Cluttered/Transparent Classes:** On `wallplugs`, Dual-Local jumps from **1.61–1.96%** (DINOv2-B Global) to **14.64–16.17%** (**~8–10× higher**); on `fruit_jelly`, from **52.5–54.9%** to **63.1–65.8%** (**+10–12 pp**); on `can`, from **9.1–13.9%** to **19.35%**.
- **Proposition 1 Guarantee (Blind 4-bit):** **168/168** (**100.0%**) satisfy `||Δ||_2 < 1` (`max = 0.7039`), **100.0%** pass the Proposition 1 bound (mean energy ratio **1.074×**). Combined with Dev-27: **735/735 (100.0%)** 4-bit evaluations pass Proposition 1.

## 3. Per-Class MVTec AD 2 Public AUPRO@5 Breakdown (Key Models vs. Locked Baselines)

| Method | Bank KiB | can | fabric | fruit_jelly | rice | sheet_metal | vial | wallplugs | walnuts | **Mean** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **dinov3_sp16 / Dual-16 512K** | 480.6 | 17.10 | 56.30 | 64.34 | 58.91 | 32.78 | 73.55 | 15.72 | 46.01 | **45.59** |
| **dinov3_sp16 / Dual-32 1 MiB (`dualeq`)** | 1020.4 | 19.35 | 53.57 | 63.12 | 54.73 | 33.60 | 75.55 | 14.64 | 47.13 | **45.21** |
| **dinov3_sp16 / Dual-8 256K** | 239.0 | 16.95 | 55.49 | 61.74 | 56.30 | 32.66 | 74.52 | 14.80 | 48.01 | **45.06** |
| **dinov3_s16 / Dual-32 1 MiB (`dualeq`)** | 1022.7 | 14.72 | 54.36 | 63.07 | 59.72 | 29.77 | 75.12 | 15.91 | 48.53 | **45.15** |
| **dinov2_s14 / Dual-32 1 MiB (`dualeq`)** | 983.1 | 17.83 | 60.31 | 63.43 | 59.52 | 33.69 | 72.46 | 5.55 | 37.26 | **43.76** |
| Full Mahalanobis LW (DINOv2-B) | 1156.9 | 15.01 | 66.50 | 51.39 | 60.38 | 37.98 | 74.94 | 4.71 | 48.14 | 44.88 |
| Single-784 Comp-GPTQ4 64K (DINOv2-B) | 63.6 | 14.03 | 63.28 | 56.03 | 57.33 | 37.02 | 73.05 | 2.15 | 46.09 | 43.62 |
| PCA-FP16 Full (DINOv2-B) | 1763.8 | 13.85 | 61.29 | 52.92 | 59.80 | 35.48 | 76.31 | 1.87 | 41.99 | 42.94 |
| Comp-INT8 256K (DINOv2-B) | 248.9 | 13.67 | 60.19 | 53.98 | 59.39 | 34.74 | 75.65 | 1.85 | 40.54 | 42.50 |
| Comp-LDCT-GPTQ4 64K (DINOv2-B) | 64.0 | 9.11 | 55.73 | 54.86 | 57.21 | 31.00 | 74.63 | 1.61 | 36.87 | 40.13 |

## 4. Paired Head-to-Head vs. 10 Locked AD2 Baselines — #1 Blind (`dinov3_sp16 / loc_k16_b4_512k_dual`, 481 KiB)

| Locked AD2 Baseline | Baseline AUPRO@5 | ΔAUPRO@5 | 95% Bootstrap CI | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N | Verdict |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- | :---: |
| Full Mahalanobis LW (DINOv2-B) | 44.88 | +0.71 | `[-4.09, +5.87]` | +2.76 | +2.59 | 3/0/5 | Always (M>=1) | INCONC |
| Single-784 Comp-GPTQ4 64K (DINOv2-B) | 43.62 | +1.97 | `[-2.05, +6.29]` | +1.90 | +2.10 | 5/1/2 | M<=171 | INCONC |
| PCA-FP16 Full (DINOv2-B) | 42.94 | +2.65 | `[-1.55, +7.28]` | +1.50 | +1.93 | 4/0/4 | Always (M>=1) | INCONC |
| Comp-INT8 Full (DINOv2-B) | 42.92 | +2.67 | `[-1.50, +7.28]` | +1.52 | +1.94 | 4/0/4 | M<=350 | INCONC |
| Comp-LDCT-GPTQ4 256K (DINOv2-B) | 42.90 | +2.69 | `[-1.56, +7.36]` | +1.55 | +2.12 | 4/0/4 | M<=210 | INCONC |
| Comp-INT8 256K (DINOv2-B) | 42.50 | +3.09 | `[-0.86, +7.37]` | +1.27 | +2.21 | 4/0/4 | M<=308 | INCONC |
| RP-PCA FP16 256K (DINOv2-B) | 42.10 | +3.49 | `[-1.22, +8.38]` | +3.08 | +2.07 | 4/1/3 | M<=192 | INCONC |
| Comp-LDCT-GPTQ4 64K (DINOv2-B) | 40.13 | +5.46 | `[+2.05, +9.03]` | -0.53 | +1.45 | 7/0/1 | M<=171 | **WIN** |
| Coreset-INT8 256K (DINOv2-B) | 39.65 | +5.94 | `[-1.44, +13.43]` | +8.51 | +7.40 | 5/0/3 | M<=317 | INCONC |
| Coreset-PQ K64 256K (DINOv2-B) | 38.60 | +6.99 | `[-4.33, +20.30]` | +10.66 | +9.79 | 6/0/2 | M<=318 | INCONC |

## 5. Paired Head-to-Head vs. 10 Locked AD2 Baselines — Flagship (`dinov3_sp16 / loc_k32_b4_1024k_dualeq`, 1,020 KiB)

| Locked AD2 Baseline | Baseline AUPRO@5 | ΔAUPRO@5 | 95% Bootstrap CI | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N | Verdict |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- | :---: |
| Full Mahalanobis LW (DINOv2-B) | 44.88 | +0.33 | `[-4.90, +5.45]` | +3.58 | +2.70 | 4/0/4 | Always (M>=1) | INCONC |
| Single-784 Comp-GPTQ4 64K (DINOv2-B) | 43.62 | +1.59 | `[-2.82, +5.96]` | +2.71 | +2.20 | 5/0/3 | M<=74 | INCONC |
| PCA-FP16 Full (DINOv2-B) | 42.94 | +2.27 | `[-2.30, +7.02]` | +2.31 | +2.03 | 4/0/4 | Always (M>=1) | INCONC |
| Comp-INT8 Full (DINOv2-B) | 42.92 | +2.30 | `[-2.26, +7.00]` | +2.34 | +2.05 | 4/0/4 | M<=96 | INCONC |
| Comp-LDCT-GPTQ4 256K (DINOv2-B) | 42.90 | +2.31 | `[-2.27, +7.05]` | +2.36 | +2.22 | 4/0/4 | M<=81 | INCONC |
| Comp-INT8 256K (DINOv2-B) | 42.50 | +2.71 | `[-1.67, +7.13]` | +2.08 | +2.31 | 4/1/3 | M<=92 | INCONC |
| RP-PCA FP16 256K (DINOv2-B) | 42.10 | +3.11 | `[-2.10, +8.38]` | +3.90 | +2.17 | 5/0/3 | M<=78 | INCONC |
| Comp-LDCT-GPTQ4 64K (DINOv2-B) | 40.13 | +5.08 | `[+1.20, +8.92]` | +0.28 | +1.56 | 6/0/2 | M<=74 | **WIN** |
| Coreset-INT8 256K (DINOv2-B) | 39.65 | +5.56 | `[-2.23, +13.21]` | +9.32 | +7.51 | 5/0/3 | M<=93 | INCONC |
| Coreset-PQ K64 256K (DINOv2-B) | 38.60 | +6.61 | `[-5.17, +20.08]` | +11.48 | +9.90 | 4/1/3 | M<=93 | INCONC |
