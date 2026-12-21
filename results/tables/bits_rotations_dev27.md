# Bit-width (2/3/4-bit) and orthogonal rotation ablations on Dev-27 (100% train)

Post-hoc Dev-27 100%-train full-frame (256x256, Tesla T4x2) ablation sweeping quantization bit-width (4-bit symmetric {-7..7}, 3-bit symmetric {-3..3}, 2-bit mid-riser {-1.5,-0.5,+0.5,+1.5} with exact bit-packed byte caps) and pre-quantization orthogonal rotations (Left DCT-II, Block-Hadamard-256, and 3-seed Haar random orthogonal matrices).

Source: `data/benchmark_100pct/bits_rotations_dev27_per_class.csv` (19 arms x 27 classes = 513 rows); runner: `experiments/run_bits_rotations_dev27.py`.

## 1. Bit-width vs. column-count at 64 KiB (Left-DCT, complement side)

| Method | KiB | Cols (392/784) | AUPRO@5 | Pixel AP | I-AUROC | Ratio | ||Delta||_2 | ||Delta||_2<1 | Bound holds |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ (4-bit GPTQ, 64 KiB) | 64.0 | 80/80 | 84.39 | 55.06 | 97.36 | 1.11x | 0.272 | 27/27 | 27/27 |
| Comp-LDCT-RTN4 (4-bit RTN, 64 KiB) | 64.0 | 80/80 | 83.72 | 54.43 | 97.33 | 1.77x | 0.200 | 27/27 | 27/27 |
| Comp-LDCT-GPTQ3 (3-bit GPTQ, 64 KiB) | 63.7 | 106/106 | 84.38 | 54.88 | 97.18 | 1.47x | 0.669 | 27/27 | 27/27 |
| Comp-LDCT-RTN3 (3-bit RTN, 64 KiB) | 63.7 | 106/106 | 78.98 | 49.70 | 96.35 | 4.46x | 0.481 | 27/27 | 27/27 |
| Comp-LDCT-GPTQ2 (2-bit GPTQ, 64 KiB) | 63.8 | 157/160 | 83.88 | 52.71 | 96.77 | 2.19x | 1.506 | 0/27 | 27/27 |
| Comp-LDCT-RTN2 (2-bit RTN, 64 KiB) | 63.8 | 157/160 | 66.19 | 34.59 | 90.07 | 9.85x | 1.073 | 1/27 | 27/27 |
| Comp-FP32 oracle (3-bit column count) | 639.0 | 106/106 | 84.80 | 55.30 | 97.41 | 1.00x | 0.000 | 27/27 | 27/27 |
| Comp-FP32 oracle (2-bit column count) | 954.2 | 157/160 | 84.97 | 54.85 | 97.39 | 1.00x | 0.000 | 27/27 | 27/27 |

- Parity check vs. `benchmark_100pct_results.md`: 4-bit GPTQ 84.39 vs. 84.39 (+0.00 pp), 4-bit RTN 83.72 vs. 83.72 (-0.00 pp).
- At 64 KiB, GPTQ prevents severe collapse as bit-width drops (+5.40 pp at 3 bits, +17.69 pp at 2 bits over RTN), while 4-bit stays EQUIV to 3-bit (+0.01 pp) with byte-aligned packing and ||Delta||_2 = 0.272 < 1 on 27/27 classes.
- At 2 bits, ||Delta||_2 exceeds 1 on all 27 classes (0/27 satisfy Weyl's sufficient condition), though the exact sigma_min(U_hat) bound still holds on 27/27 classes.

## 2. Bit-width at 16 KiB (Left-DCT, GPTQ)

| Method | KiB | Cols (392/784) | AUPRO@5 | Pixel AP | I-AUROC | Ratio | ||Delta||_2 | ||Delta||_2<1 | Bound holds |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ (4-bit GPTQ, 16 KiB) | 15.8 | 16/16 | 78.28 | 49.50 | 95.41 | 1.32x | 0.211 | 27/27 | 27/27 |
| Comp-LDCT-GPTQ3 (3-bit GPTQ, 16 KiB) | 15.9 | 22/21 | 79.80 | 52.01 | 95.87 | 2.25x | 0.519 | 27/27 | 27/27 |
| Comp-LDCT-GPTQ2 (2-bit GPTQ, 16 KiB) | 15.8 | 32/32 | 80.80 | 50.87 | 95.83 | 3.64x | 1.120 | 0/27 | 27/27 |

- At an extreme 16 KiB budget, 3-bit (79.80%) and 2-bit (80.80%) GPTQ recover +1.52 and +2.52 pp over 4-bit (78.28%) by keeping 1.3x / 2.0x more columns, at the cost of higher normal-energy leakage (2.25x / 3.64x) and losing byte alignment (3-bit) or the ||Delta||_2 < 1 Weyl guarantee (2-bit).

## 3. Pre-quantization orthogonal rotation at 64 KiB (4-bit, 80/80 cols)

| Method | KiB | Cols (392/784) | AUPRO@5 | Pixel AP | I-AUROC | Ratio | ||Delta||_2 | ||Delta||_2<1 | Bound holds |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-Had256-GPTQ4 (Block-Hadamard-256 + GPTQ4) | 64.0 | 80/80 | 84.38 | 55.01 | 97.30 | 1.11x | 0.269 | 27/27 | 27/27 |
| Comp-Had256-RTN4 (Block-Hadamard-256 + RTN4) | 64.0 | 80/80 | 83.53 | 54.53 | 97.27 | 1.77x | 0.196 | 27/27 | 27/27 |
| Comp-Haar-GPTQ4 (Random orth. seed 0 + GPTQ4) | 64.0 | 80/80 | 84.36 | 55.21 | 97.33 | 1.11x | 0.274 | 27/27 | 27/27 |
| Comp-Haar-GPTQ4 (Random orth. seed 1 + GPTQ4) | 64.0 | 80/80 | 84.37 | 55.15 | 97.28 | 1.11x | 0.276 | 27/27 | 27/27 |
| Comp-Haar-GPTQ4 (Random orth. seed 2 + GPTQ4) | 64.0 | 80/80 | 84.24 | 55.12 | 97.30 | 1.12x | 0.280 | 27/27 | 27/27 |
| Comp-Haar-RTN4 (Random orth. seed 0 + RTN4) | 64.0 | 80/80 | 83.56 | 54.53 | 97.21 | 1.80x | 0.204 | 27/27 | 27/27 |
| Comp-Haar-RTN4 (Random orth. seed 1 + RTN4) | 64.0 | 80/80 | 83.92 | 54.50 | 97.36 | 1.81x | 0.202 | 27/27 | 27/27 |
| Comp-Haar-RTN4 (Random orth. seed 2 + RTN4) | 64.0 | 80/80 | 83.66 | 54.49 | 97.33 | 1.82x | 0.207 | 27/27 | 27/27 |

- 3-seed Haar random orthogonal summary: GPTQ4 = 84.32 +/- 0.07% AUPRO@5; RTN4 = 83.71 +/- 0.19% AUPRO@5.
- Left DCT-II (84.39%) is EQUIV to Block-Hadamard-256 (84.38%) and Haar random orthogonal matrices (84.32 +/- 0.07%) while remaining global for any D, deterministic across platforms, and zero-byte.

## 4. Paired Wilcoxon + Holm contrasts (Comp-LDCT-GPTQ4 ★ @ 64 KiB minus row, 27 classes)

| Contrast | Delta (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict (+/-0.50 pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB minus Comp-LDCT-GPTQ3 @ 64 KiB | +0.02 | [-0.25, +0.26] | 13/27 | 1.0000 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB minus Comp-LDCT-GPTQ2 @ 64 KiB | +0.51 | [-0.25, +1.19] | 18/27 | 0.2083 | INCONC |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB minus Comp-LDCT-RTN4 @ 64 KiB | +0.65 | [+0.19, +1.18] | 20/27 | 0.0933 | INCONC |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB minus Comp-Had256-GPTQ4 @ 64 KiB | +0.00 | [-0.09, +0.10] | 12/27 | 1.0000 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB minus Comp-Haar-GPTQ4 (seed 0) @ 64 KiB | +0.02 | [-0.10, +0.14] | 14/27 | 1.0000 | EQUIV |

- Class-level bootstrap (10,000 resamples, seed 0) + two-sided paired Wilcoxon with Holm adjustment over the 5 contrasts.
