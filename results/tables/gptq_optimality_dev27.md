# Dev-27 GPTQ optimality, stronger RTN baselines, 16 KiB oracle mechanism, and low-sample stability (100% train)

Post-hoc Dev-27 100%-train full-frame (256x256, Tesla T4x2, PyTorch 2.11.0+cu130, 65.6 min) reviewer-hardening study covering: (A) stronger byte-matched RTN baselines (56-grid MSE-clip, diag(H_gamma)-weighted clip, asymmetric min-max, and group-64 scales), (B) 1-pass GPTQ vs. 10-pass exact coordinate descent, (C) exact projected Hessian (I-P_m)C_s(I-P_m) vs. full damped C_s, (D) 16 KiB damping/off-diagonal sensitivity and 3-bit/2-bit RTN controls, (E) spectral decomposition of the 16 KiB oracle-surpass effect, and (F) low-sample (N = 10, 20, 50 x 3 seeds) covariance stability.

Source: `data/benchmark_100pct/gptq_optimality_dev27_per_class.csv` (86 arms x 27 classes = 2,322 rows); runner: `experiments/run_gptq_optimality_dev27.py`.

## 1. Group A: Stronger byte-matched RTN baselines vs. GPTQ

| Method | KiB | Cols (392/784) | AUPRO@5 | Pixel AP | I-AUROC | Obj(H_gamma) | Ratio | sigma_min | Enc (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ (64 KiB, 4-bit) | 64.0 | 80/80 | 84.39 | 55.06 | 97.36 | 0.046 | 1.11x | 0.884 | 308.9 |
| Comp-LDCT-RTN4 peak (64 KiB, 4-bit) | 64.0 | 80/80 | 83.72 | 54.43 | 97.33 | 0.236 | 1.77x | 0.948 | 1.3 |
| Comp-LDCT-Clip4 56-grid MSE-clip (64 KiB, 4-bit) | 64.0 | 80/80 | 83.98 | 55.06 | 97.35 | 0.151 | 1.51x | 0.945 | 68.9 |
| Comp-LDCT-RTN4 group-64 scales (64 KiB, 4-bit) | 63.9 | 76/75 | 83.87 | 54.87 | 97.32 | 0.134 | 1.48x | 0.960 | 4.4 |
| Comp-LDCT-GPTQ4 ★ (16 KiB, 4-bit) | 15.8 | 16/16 | 78.28 | 49.50 | 95.41 | 0.008 | 1.32x | 0.951 | 238.2 |
| Comp-LDCT-RTN4 peak (16 KiB, 4-bit) | 15.8 | 16/16 | 69.93 | 44.30 | 92.91 | 0.042 | 3.03x | 0.984 | 0.7 |
| Comp-LDCT-Clip4 56-grid MSE-clip (16 KiB, 4-bit) | 15.8 | 16/16 | 73.16 | 47.35 | 94.45 | 0.027 | 2.33x | 0.975 | 31.2 |
| Comp-LDCT-Clip4 diag(H)-weighted clip (16 KiB, 4-bit) | 15.8 | 16/16 | 73.17 | 47.13 | 94.40 | 0.027 | 2.33x | 0.975 | 32.6 |
| Comp-LDCT-RTN4 asymmetric min-max (16 KiB, 4-bit) | 15.8 | 16/16 | 72.14 | 45.53 | 94.11 | 0.032 | 2.55x | 0.986 | 0.9 |
| Comp-LDCT-RTN4 group-64 scales (16 KiB, 4-bit) | 15.6 | 15/15 | 72.59 | 45.07 | 94.33 | 0.024 | 2.33x | 0.987 | 3.4 |
| Comp-LDCT-GPTQ3 (64 KiB, 3-bit) | 63.7 | 106/106 | 84.38 | 54.88 | 97.18 | 0.337 | 1.47x | 0.748 | 333.1 |
| Comp-LDCT-RTN3 peak (64 KiB, 3-bit) | 63.7 | 106/106 | 78.98 | 49.70 | 96.35 | 1.715 | 4.46x | 0.885 | 1.8 |
| Comp-LDCT-RTN3 56-grid MSE-clip (64 KiB, 3-bit) | 63.7 | 106/106 | 82.39 | 53.40 | 97.15 | 0.730 | 2.70x | 0.869 | 90.8 |
| Comp-LDCT-RTN3 diag(H)-weighted clip (64 KiB, 3-bit) | 63.7 | 106/106 | 82.47 | 53.34 | 97.15 | 0.728 | 2.69x | 0.868 | 93.7 |
| Comp-LDCT-RTN3 asymmetric min-max (64 KiB, 3-bit) | 63.9 | 106/105 | 81.67 | 52.64 | 97.07 | 1.106 | 3.32x | 0.900 | 1.9 |
| Comp-LDCT-RTN3 group-64 scales (64 KiB, 3-bit) | 63.7 | 99/98 | 81.90 | 52.92 | 97.01 | 0.959 | 3.22x | 0.909 | 4.5 |

- Parity vs. `benchmark_100pct_results.md`: Comp-LDCT-GPTQ4 @ 64 KiB = 84.39 (+0.001 pp), Comp-LDCT-RTN4 @ 64 KiB = 83.72 (0.000 pp), Comp-LDCT-GPTQ4 @ 16 KiB = 78.28 (-0.001 pp).
- At 16 KiB (4-bit), GPTQ (78.28%) WINs against every stronger RTN baseline by +4.85 to +8.05 pp (24-26/27 classes, Holm p < 0.0001). At 64 KiB (3-bit), GPTQ (84.38%) WINs against all five RTN variants by +1.85 to +5.15 pp (21-23/27 classes, Holm p <= 0.0004).

## 2. Group B: 1-pass GPTQ vs. 10-pass exact coordinate descent

| Method | KiB | Cols (392/784) | AUPRO@5 | Pixel AP | I-AUROC | Obj(H_gamma) | Ratio | sigma_min | Enc (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ 1-pass (16 KiB, 4-bit) | 15.8 | 16/16 | 78.28 | 49.50 | 95.41 | 0.008 | 1.32x | 0.951 | 238.2 |
| Comp-LDCT-CD4 GPTQ init + 10 sweeps (16 KiB, 4-bit) | 15.8 | 16/16 | 78.37 | 49.56 | 95.43 | 0.008 | 1.31x | 0.951 | 720.8 |
| Comp-LDCT-CD4 RTN init + 10 sweeps (16 KiB, 4-bit) | 15.8 | 16/16 | 78.01 | 49.68 | 95.48 | 0.013 | 1.52x | 0.976 | 987.3 |
| Comp-LDCT-RTN4 peak (16 KiB, 4-bit) | 15.8 | 16/16 | 69.93 | 44.30 | 92.91 | 0.042 | 3.03x | 0.984 | 0.7 |
| Comp-LDCT-GPTQ3 1-pass (64 KiB, 3-bit) | 63.7 | 106/106 | 84.38 | 54.88 | 97.18 | 0.337 | 1.47x | 0.748 | 333.1 |
| Comp-LDCT-GPTQ3 + 10-pass CD (64 KiB, 3-bit) | 63.7 | 106/106 | 84.35 | 54.80 | 97.20 | 0.327 | 1.45x | 0.749 | 1199.0 |
| Comp-LDCT-RTN3 + 10-pass CD (64 KiB, 3-bit) | 63.7 | 106/106 | 84.19 | 54.31 | 96.96 | 0.520 | 1.75x | 0.832 | 1871.1 |
| Comp-LDCT-RTN3 peak (64 KiB, 3-bit) | 63.7 | 106/106 | 78.98 | 49.70 | 96.35 | 1.715 | 4.46x | 0.885 | 1.8 |
| Comp-LDCT-GPTQ2 1-pass (64 KiB, 2-bit) | 63.8 | 157/160 | 83.88 | 52.71 | 96.77 | 2.050 | 2.19x | 0.609 | 393.0 |
| Comp-LDCT-GPTQ2 + 10-pass CD (64 KiB, 2-bit) | 63.8 | 157/160 | 83.95 | 52.71 | 96.74 | 1.987 | 2.13x | 0.609 | 1493.9 |
| Comp-LDCT-RTN2 + 10-pass CD (64 KiB, 2-bit) | 63.8 | 157/160 | 83.29 | 51.74 | 96.29 | 3.142 | 2.66x | 0.760 | 2515.4 |
| Comp-LDCT-RTN2 peak (64 KiB, 2-bit) | 63.8 | 157/160 | 66.19 | 34.59 | 90.07 | 10.677 | 9.85x | 0.826 | 2.4 |

- 1-pass GPTQ is EQUIV to GPTQ + 10-pass CD at 16 KiB 4-bit (+0.08 pp), 64 KiB 3-bit (-0.02 pp), and 64 KiB 2-bit (+0.06 pp) while encoding 3-4x faster.
- At 64 KiB 2-bit, 1-pass GPTQ beats RTN + 10-pass CD by +0.57 pp (WIN, 19/27 classes, Holm p = 0.0277).

## 3. Groups C & D: Projected Hessian, 16 KiB damping / off-diagonal sweep, and 16 KiB 3-bit / 2-bit RTN

| Method | KiB | Cols (392/784) | AUPRO@5 | Pixel AP | I-AUROC | Obj(H_gamma) | Ratio | sigma_min | Enc (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ full damped C_s (64 KiB) | 64.0 | 80/80 | 84.39 | 55.06 | 97.36 | 0.046 | 1.11x | 0.884 | 308.9 |
| Comp-LDCT-ProjGPTQ4 projected Hessian (64 KiB) | 64.0 | 80/80 | 84.41 | 55.19 | 97.36 | 0.043 | 1.10x | 0.830 | 292.4 |
| Comp-LDCT-GPTQ4 ★ full damped C_s (16 KiB) | 15.8 | 16/16 | 78.28 | 49.50 | 95.41 | 0.008 | 1.32x | 0.951 | 238.2 |
| Comp-LDCT-ProjGPTQ4 projected Hessian (16 KiB) | 15.8 | 16/16 | 78.14 | 49.80 | 95.44 | 0.008 | 1.32x | 0.931 | 235.6 |
| Comp-LDCT-GPTQ4 gamma=0 (16 KiB) | 15.8 | 16/16 | 78.05 | 49.71 | 95.57 | 0.007 | 1.31x | 0.910 | 238.5 |
| Comp-LDCT-GPTQ4 gamma=1e-4 (16 KiB) | 15.8 | 16/16 | 77.88 | 49.83 | 95.47 | 0.007 | 1.31x | 0.912 | 239.6 |
| Comp-LDCT-GPTQ4 gamma=1e-3 (16 KiB) | 15.8 | 16/16 | 77.91 | 49.97 | 95.32 | 0.007 | 1.31x | 0.923 | 232.2 |
| Comp-LDCT-GPTQ4 gamma=0.1 (16 KiB) | 15.8 | 16/16 | 78.34 | 49.88 | 95.41 | 0.013 | 1.35x | 0.972 | 236.6 |
| Comp-LDCT-GPTQ4 gamma=1.0 (16 KiB) | 15.8 | 16/16 | 77.49 | 49.41 | 95.29 | 0.055 | 1.51x | 0.981 | 255.8 |
| Comp-LDCT-GPTQ4 off-diag x0.25 (16 KiB) | 15.8 | 16/16 | 76.86 | 48.80 | 95.05 | 0.035 | 1.63x | 0.981 | 243.5 |
| Comp-LDCT-GPTQ4 off-diag x0.50 (16 KiB) | 15.8 | 16/16 | 77.51 | 49.29 | 95.35 | 0.028 | 1.48x | 0.980 | 237.2 |
| Comp-LDCT-GPTQ4 off-diag x0.75 (16 KiB) | 15.8 | 16/16 | 78.08 | 49.77 | 95.46 | 0.019 | 1.39x | 0.977 | 235.8 |
| Comp-LDCT-GPTQ3 (16 KiB, 3-bit) | 15.9 | 22/21 | 79.80 | 52.01 | 95.87 | 0.061 | 2.25x | 0.902 | 265.5 |
| Comp-LDCT-RTN3 peak (16 KiB, 3-bit) | 15.9 | 22/21 | 56.94 | 33.20 | 85.22 | 0.307 | 9.14x | 0.976 | 0.8 |
| Comp-LDCT-GPTQ2 (16 KiB, 2-bit) | 15.8 | 32/32 | 80.80 | 50.87 | 95.83 | 0.379 | 3.64x | 0.875 | 265.9 |
| Comp-LDCT-RTN2 peak (16 KiB, 2-bit) | 15.8 | 32/32 | 46.44 | 21.61 | 79.37 | 1.961 | 20.21x | 0.991 | 1.0 |

- Full damped C_s is EQUIV to exact projected Hessian at 64 KiB (84.39 vs. 84.41, -0.02 pp) and keeps stronger conditioning (sigma_min = 0.884 vs. 0.830).
- At 16 KiB, off-diagonal scaling yields a monotonic progression from 69.93% (lambda=0) -> 76.86% (0.25) -> 77.51% (0.50) -> 78.08% (0.75) -> 78.28% (1.0).
- Completing 16 KiB bit-width controls: 3-bit RTN collapses to 56.94% (9.14x ratio; GPTQ +22.86 pp) and 2-bit RTN collapses to 46.44% (20.21x ratio; GPTQ +34.36 pp).

## 4. Group E: 16 KiB oracle-surpass spectral decomposition

| Method | KiB | Cols | AUPRO@5 | Pixel AP | Ratio | Mass (Keep / DropC / Princ) | Energy (Keep / DropC / Princ) | Pixel SNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-FP32 contiguous oracle (16 cols/scale) | 99.0 | 16/16 | 77.51 | 49.91 | 1.00x | 100.0% / 0.0% / 0.00% | 100.0% / 0.0% / 0.0% | 6.06 |
| Comp-FP32 strided oracle (16 cols/scale) | 99.0 | 16/16 | 81.43 | 50.23 | 1.00x | 100.0% / 0.0% / 0.00% | 100.0% / 0.0% / 0.0% | 5.53 |
| Comp-LDCT-GPTQ4 ★ (16 KiB) | 15.8 | 16/16 | 78.28 | 49.50 | 1.32x | 97.7% / 1.2% / 1.19% | 74.2% / 4.1% / 21.8% | 5.50 |
| Comp-LDCT-CD4 GPTQ+CD10 (16 KiB) | 15.8 | 16/16 | 78.37 | 49.56 | 1.31x | 97.6% / 1.2% / 1.20% | 74.8% / 4.1% / 21.1% | 5.50 |
| Comp-LDCT-RTN4 peak (16 KiB) | 15.8 | 16/16 | 69.93 | 44.30 | 3.03x | 98.4% / 0.4% / 1.17% | 33.5% / 0.6% / 65.9% | 3.30 |
| Comp-FP32 contiguous oracle (80 cols/scale) | 483.0 | 80/80 | 84.41 | 55.22 | 1.00x | 100.0% / 0.0% / 0.00% | 100.0% / 0.0% / 0.0% | 6.36 |
| Comp-LDCT-GPTQ4 ★ (64 KiB) | 64.0 | 80/80 | 84.39 | 55.06 | 1.11x | 97.9% / 0.8% / 1.37% | 88.3% / 1.4% / 10.3% | 6.05 |
| Comp-LDCT-RTN4 peak (64 KiB) | 64.0 | 80/80 | 83.72 | 54.43 | 1.77x | 98.4% / 0.3% / 1.34% | 56.2% / 0.3% / 43.4% | 4.45 |

- At 16 cols/scale, strided sampling across the full complement beats contiguous lowest-variance columns by +3.77 pp AUPRO@5 (81.43 vs. 77.51, WIN, 23/27 classes, Holm p < 0.0001).
- GPTQ4 at 16 KiB (78.28, +0.71 pp paired WIN vs. contiguous oracle) steers quantization residuals away from the principal subspace U_k (21.8% energy vs. 65.9% for RTN) and puts ~3x more mass (1.1% vs. 0.4%) into the dropped mid-variance complement U_{perp \ m}, partially mimicking strided coverage while Pixel AP (49.50 vs. 49.91) and Pixel SNR (5.50 vs. 6.06) decrease slightly as theory predicts.

## 5. Group F: Low-sample covariance stability (mean +/- SD over 3 random subsets)

| Train N | Method | AUPRO@5 (Mean +/- SD) | Pixel AP (Mean +/- SD) | Ratio |
| :--- | ---: | ---: | ---: | ---: |
| N = 10 | Comp-FP32 oracle (64 KiB cols) | 83.12 +/- 0.53 | 53.56 +/- 0.94 | 1.00x |
| N = 10 | Comp-LDCT-GPTQ4 ★ (64 KiB) | 83.13 +/- 0.48 | 53.55 +/- 0.96 | 1.13x |
| N = 10 | Comp-LDCT-RTN4 (64 KiB) | 82.57 +/- 0.57 | 53.19 +/- 1.03 | 2.01x |
| N = 10 | Comp-LDCT-GPTQ4 ★ (16 KiB) | 76.85 +/- 0.30 | 48.66 +/- 0.64 | 1.38x |
| N = 10 | Comp-LDCT-RTN4 (16 KiB) | 71.26 +/- 0.87 | 45.13 +/- 0.70 | 3.53x |
| N = 20 | Comp-FP32 oracle (64 KiB cols) | 83.92 +/- 0.21 | 54.46 +/- 0.21 | 1.00x |
| N = 20 | Comp-LDCT-GPTQ4 ★ (64 KiB) | 83.86 +/- 0.21 | 54.26 +/- 0.26 | 1.12x |
| N = 20 | Comp-LDCT-RTN4 (64 KiB) | 83.33 +/- 0.18 | 53.82 +/- 0.39 | 1.88x |
| N = 20 | Comp-LDCT-GPTQ4 ★ (16 KiB) | 77.32 +/- 0.55 | 48.97 +/- 0.42 | 1.35x |
| N = 20 | Comp-LDCT-RTN4 (16 KiB) | 71.09 +/- 0.36 | 44.96 +/- 0.29 | 3.24x |
| N = 50 | Comp-FP32 oracle (64 KiB cols) | 84.25 +/- 0.01 | 54.75 +/- 0.26 | 1.00x |
| N = 50 | Comp-LDCT-GPTQ4 ★ (64 KiB) | 84.19 +/- 0.00 | 54.63 +/- 0.31 | 1.11x |
| N = 50 | Comp-LDCT-RTN4 (64 KiB) | 83.72 +/- 0.20 | 54.22 +/- 0.18 | 1.82x |
| N = 50 | Comp-LDCT-GPTQ4 ★ (16 KiB) | 77.54 +/- 0.20 | 49.27 +/- 0.57 | 1.33x |
| N = 50 | Comp-LDCT-RTN4 (16 KiB) | 70.43 +/- 0.67 | 44.31 +/- 0.51 | 3.09x |

- Even with N = 10 normal build images per class, Comp-LDCT-GPTQ4 at 64 KiB matches the FP32 oracle (83.13 vs. 83.12, ratio 1.13x) and beats RTN by +5.59 pp at 16 KiB (76.85 vs. 71.26).

## 6. Paired class-level Wilcoxon + Holm contrasts (27 classes, +/-0.50 pp margin)

| Family | Contrast | Delta (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 KiB 4-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq16k_minus_rtn_peak | +8.05 | [+5.86, +10.41] | 24/27 | < 0.0001 | WIN |
| 16 KiB 4-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq16k_minus_rtn_mseclip | +4.88 | [+3.28, +6.58] | 24/27 | < 0.0001 | WIN |
| 16 KiB 4-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq16k_minus_rtn_diaghclip | +4.85 | [+3.20, +6.57] | 25/27 | < 0.0001 | WIN |
| 16 KiB 4-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq16k_minus_rtn_asym | +5.86 | [+4.26, +7.56] | 26/27 | < 0.0001 | WIN |
| 16 KiB 4-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq16k_minus_rtn_group64 | +5.44 | [+4.24, +6.78] | 26/27 | < 0.0001 | WIN |
| 64 KiB 3-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq3b_minus_rtn_peak | +5.15 | [+3.13, +7.35] | 22/27 | < 0.0001 | WIN |
| 64 KiB 3-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq3b_minus_rtn_mseclip | +1.91 | [+0.95, +3.06] | 21/27 | 0.0004 | WIN |
| 64 KiB 3-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq3b_minus_rtn_diaghclip | +1.85 | [+0.91, +2.97] | 21/27 | 0.0004 | WIN |
| 64 KiB 3-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq3b_minus_rtn_asym | +2.58 | [+1.36, +3.97] | 23/27 | 0.0001 | WIN |
| 64 KiB 3-bit: GPTQ vs. stronger byte-matched RTN baselines | gptq3b_minus_rtn_group64 | +2.34 | [+1.30, +3.52] | 22/27 | < 0.0001 | WIN |
| 1-pass GPTQ vs. 10-pass exact coordinate descent | cd10_minus_gptq_16k4 | +0.08 | [-0.09, +0.26] | 14/27 | 1.0000 | EQUIV |
| 1-pass GPTQ vs. 10-pass exact coordinate descent | gptq_minus_rtncd10_16k4 | +0.20 | [-0.39, +0.85] | 14/27 | 1.0000 | INCONC |
| 1-pass GPTQ vs. 10-pass exact coordinate descent | cd10_minus_gptq_64k3 | -0.02 | [-0.09, +0.04] | 12/27 | 1.0000 | EQUIV |
| 1-pass GPTQ vs. 10-pass exact coordinate descent | gptq_minus_rtncd10_64k3 | +0.19 | [-0.07, +0.44] | 18/27 | 1.0000 | EQUIV |
| 1-pass GPTQ vs. 10-pass exact coordinate descent | cd10_minus_gptq_64k2 | +0.06 | [-0.01, +0.14] | 17/27 | 1.0000 | EQUIV |
| 1-pass GPTQ vs. 10-pass exact coordinate descent | gptq_minus_rtncd10_64k2 | +0.57 | [+0.25, +0.91] | 19/27 | 0.0277 | WIN |
| Projected Hessian vs. full C_s and 16 KiB oracle mechanism | fullh_minus_projh_64k | -0.02 | [-0.09, +0.04] | 16/27 | 1.0000 | EQUIV |
| Projected Hessian vs. full C_s and 16 KiB oracle mechanism | fullh_minus_projh_16k | +0.13 | [-0.26, +0.53] | 16/27 | 1.0000 | INCONC |
| Projected Hessian vs. full C_s and 16 KiB oracle mechanism | strided_minus_contig_or16k | +3.77 | [+2.52, +5.02] | 23/27 | < 0.0001 | WIN |
| Projected Hessian vs. full C_s and 16 KiB oracle mechanism | gptq16k_minus_contig_or16k | +0.71 | [+0.35, +1.12] | 23/27 | 0.0010 | WIN |

- Class-level paired bootstrap (10,000 resamples) + two-sided Wilcoxon signed-rank test with Holm correction within each contrast family.
