# 100%-train full-frame ablation study (Dev-27, 256x256)

All design, mechanism, architecture, post-processing, allocation, and hyper-parameter ablations on 100% of the official normal train splits (3,629 MVTec AD + 8,659 VisA images, full-frame, 256x256 on Tesla T4). Main results, rate-quality curves, cross-backbone comparisons, and statistical contrasts live in [benchmark_100pct_results.md](benchmark_100pct_results.md).

## 1. Rotation x INT4 quantizer and GPTQ Hessian mechanism

| Budget | Method / variant | KiB | Dev-27 AUPRO@5 | Small-AUPRO@5 | Pixel AP | I-AUROC | Leakage | M3 bound |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 KiB | Comp-RTN4 (no rotation) | 63.97 | 78.12 | 75.22 | 49.52 | 95.87 | 4.563 | 27/27 |
| 64 KiB | Comp-DCT2D-RTN4 | 63.97 | 83.64 | 82.84 | 54.34 | 97.36 |  |  |
| 64 KiB | Comp-LDCT-RTN4 | 63.97 | 83.72 | 82.87 | 54.42 | 97.33 | 1.772 | 27/27 |
| 64 KiB | Comp-LDCT-Clip4 | 63.97 | 84.00 | 83.06 | 54.90 | 97.35 | 1.520 | 27/27 |
| 64 KiB | Comp-GPTQ4 (no rotation) | 63.97 | 83.41 | 82.85 | 53.55 | 96.69 | 1.960 | 27/27 |
| 64 KiB | Comp-DCT2D-GPTQ4 | 63.97 | 84.33 | 83.64 | 55.09 | 97.34 |  |  |
| 64 KiB | Comp-LDCT-GPTQ4 ★ (full-H default) | 63.97 | 84.39 | 83.82 | 55.07 | 97.36 | 1.107 | 27/27 |
| 64 KiB | Comp-LDCT-GPTQ4 (Hessian = I) | 63.97 | 83.72 | 82.87 | 54.42 | 97.33 | 1.772 | 27/27 |
| 64 KiB | Comp-LDCT-GPTQ4 (Hessian = diag) | 63.97 | 83.72 | 82.87 | 54.42 | 97.33 | 1.772 | 27/27 |
| 64 KiB | Comp-LDCT-GPTQ4 (Hessian off-diag x0.5) | 63.97 | 84.26 | 83.77 | 54.88 | 97.29 | 1.176 | 27/27 |
| 64 KiB | Comp-LDCT-Clip4 (diag(H)-weighted) | 63.97 | 84.00 | 83.02 | 54.89 | 97.34 | 1.520 | 27/27 |
| 16 KiB | Comp-RTN4 | 15.71 | 38.25 | 36.62 | 17.20 | 71.79 | 25.889 | 27/27 |
| 16 KiB | Comp-LDCT-RTN4 | 15.71 | 69.93 | 65.57 | 44.30 | 92.91 | 3.031 | 27/27 |
| 16 KiB | Comp-LDCT-Clip4 | 15.71 | 72.48 | 67.45 | 46.82 | 94.25 | 2.361 | 27/27 |
| 16 KiB | Comp-LDCT-GPTQ4 ★ | 15.71 | 78.28 | 75.60 | 49.50 | 95.41 | 1.317 | 27/27 |
| full rank | Comp-RTN4 | 158.90 | 83.72 | 82.85 | 53.59 | 97.37 | 2.229 | 27/27 |
| full rank | Comp-DCT2D-RTN4 | 158.90 | 84.71 | 84.46 | 54.33 | 97.39 |  |  |
| full rank | Comp-LDCT-RTN4 | 158.90 | 84.74 | 84.62 | 54.26 | 97.36 | 1.490 | 27/27 |
| full rank | Comp-LDCT-GPTQ4 ★ | 158.90 | 85.13 | 85.11 | 54.63 | 97.36 | 1.061 | 27/27 |

- Theorem M3 bound holds in 1,350/1,350 class x bank x scale evaluations across the entire Kaggle 100%-train suite.
- Both off-diagonal covariance terms in the GPTQ Hessian and left DCT rotation are essential: setting Hessian = I or diag(H) collapses GPTQ4 back to Comp-LDCT-RTN4 (83.72 vs 84.39 at 64 KiB), while removing rotation drops 16 KiB AUPRO@5 from 78.28 to 38.25.

## 2. Input resolution sweep (64 KiB vs full-rank PCA-FP16)

| Scales (px) | 64 KiB AUPRO@5 | 64 KiB Small-AUPRO@5 | 64 KiB Pixel AP | 64 KiB I-AUROC | PCA-FP16 full AUPRO@5 | PCA-FP16 KiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 224 | 69.88 | 64.46 | 43.97 | 95.59 | 69.82 | 862.33 |
| 392 | 80.49 | 77.64 | 49.63 | 97.14 |  |  |
| 518 | 83.05 | 82.08 | 51.81 | 97.23 | 83.15 | 851.88 |
| 784 | 84.80 | 85.37 | 54.02 | 97.01 |  |  |
| 224+392 | 78.22 | 74.66 | 49.50 | 96.97 | 79.04 | 1726.56 |
| 224+518 | 80.65 | 78.26 | 51.73 | 97.16 |  |  |
| 392+518 | 82.71 | 80.82 | 52.97 | 97.34 | 83.38 | 1716.11 |
| 392+784 (default) | 84.39 | 83.82 | 55.07 | 97.36 | 85.13 | 1689.80 |
| 518+784 | 84.75 | 84.34 | 55.38 | 97.24 | 85.40 | 1677.30 |

- Default 392+784 (84.39) beats 392+518 (82.71, WIN +1.65 pp) and 224+392 (78.22); 518+784 reaches 84.75 (+0.35 pp, INCONC) at higher backbone compute; single-scale 784 reaches 84.80 on Dev-27 (INCONC) with lower Pixel AP (54.02 vs 55.07) and I-AUROC (97.01 vs 97.36).

## 3. DINOv2-B/14 block-depth sweep

| Blocks | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-RTN4 @ 64 KiB | PCA-FP16 full rank | GPTQ4 - RTN4 (pp) | GPTQ4 Leakage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1-4 (early) | 69.77 | 61.55 | 69.86 | +8.22 | 1.144 |
| 5-8 (mid, default) | 84.39 | 83.72 | 85.13 | +0.67 | 1.107 |
| 5-9 (mid+) | 85.30 | 84.51 | 85.83 | +0.80 | 1.109 |
| 8-11 (late) | 83.51 | 82.62 | 83.58 | +0.89 | 1.136 |

- GPTQ beats RTN across every depth (+0.67 to +8.22 pp). Mid blocks 5-8 strongly beat early 1-4 (+14.59 pp, WIN) and outperform late 8-11 (+0.86 pp). Blocks 5-9 lift both uncompressed PCA-FP16 (85.83 vs 85.13, +0.70 pp) and Comp-LDCT-GPTQ4 @ 64 KiB (85.30 vs 84.39, +0.91 pp), narrowing the 64 KiB gap to full FP16 from 0.74 to 0.53 pp and widening GPTQ4 over RTN4 to +0.80 pp; blocks 5-8 were retained because they were locked by protocol before blind holdout evaluation (and skip one extra transformer block).

## 4. Scale fusion, post-processing, and byte / column allocation

| Group | Setting | Budget | MVTec AUPRO@5 | VisA AUPRO@5 | Dev-27 AUPRO@5 | Small-AUPRO@5 | Pixel AP | I-AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scale fusion | 0.2 / 0.8 | 64 KiB | 83.81 | 85.41 | 84.61 | 84.40 | 55.30 | 97.24 |
| Scale fusion | 0.3 / 0.7 | 64 KiB | 83.64 | 85.53 | 84.59 | 84.22 | 55.32 | 97.32 |
| Scale fusion | 0.4 / 0.6 (default) | 64 KiB | 83.35 | 85.43 | 84.39 | 83.82 | 55.07 | 97.36 |
| Scale fusion | 0.5 / 0.5 | 64 KiB | 82.96 | 85.09 | 84.02 | 83.21 | 54.57 | 97.36 |
| Scale fusion | 0.6 / 0.4 | 64 KiB | 82.46 | 84.49 | 83.48 | 82.33 | 53.86 | 97.33 |
| Scale fusion | 0.7 / 0.3 | 64 KiB | 81.88 | 83.63 | 82.75 | 81.17 | 52.98 | 97.27 |
| Blur | none | 64 KiB | 83.37 | 85.39 | 84.38 | 83.90 | 54.90 | 97.35 |
| Blur | box 3x3 | 64 KiB | 83.35 | 85.43 | 84.39 | 83.82 | 55.07 | 97.36 |
| Blur | Gaussian k=3 (default) | 64 KiB | 83.35 | 85.43 | 84.39 | 83.82 | 55.07 | 97.36 |
| Blur | Gaussian k=25 | 64 KiB | 81.60 | 83.52 | 82.56 | 80.27 | 54.80 | 97.32 |
| Image top-k | 0.5% | 64 KiB | 83.35 | 85.43 | 84.39 | 83.82 | 55.07 | 97.18 |
| Image top-k | 1.0% (default) | 64 KiB | 83.35 | 85.43 | 84.39 | 83.82 | 55.07 | 97.36 |
| Image top-k | 2.0% | 64 KiB | 83.35 | 85.43 | 84.39 | 83.82 | 55.07 | 97.28 |
| Byte/col split | contiguous, equal 50/50 (default) | 64 KiB | 83.35 | 85.43 | 84.39 | 83.82 | 55.07 | 97.36 |
| Byte/col split | strided columns, equal 50/50 | 64 KiB | 83.16 | 86.29 | 84.72 | 84.60 | 53.92 | 97.17 |
| Byte/col split | contiguous, rank-proportional | 64 KiB | 83.43 | 85.51 | 84.47 | 83.99 | 55.17 | 97.35 |
| Byte/col split | contiguous, 40/60 fusion ratio | 64 KiB | 83.66 | 85.75 | 84.70 | 84.40 | 55.31 | 97.28 |
| Byte/col split | contiguous, equal 50/50 (default) | 128 KiB | 83.51 | 86.55 | 85.03 | 84.89 | 54.71 | 97.36 |
| Byte/col split | strided columns, equal 50/50 | 128 KiB | 83.41 | 86.66 | 85.03 | 84.87 | 54.69 | 97.35 |
| Byte/col split | contiguous, rank-proportional | 128 KiB | 83.57 | 86.67 | 85.12 | 85.07 | 54.73 | 97.37 |
| Byte/col split | contiguous, 40/60 fusion ratio | 128 KiB | 83.76 | 86.70 | 85.23 | 85.33 | 54.94 | 97.35 |

- Fusion 0.4/0.6 sits near the flat optimum (0.2/0.8 and 0.3/0.7 gain ~0.20 pp on Dev-27 with slightly lower I-AUROC; 0.5/0.5 is EQUIV at -0.36 pp). Wide Gaussian blur k=25 hurts localization (-1.83 pp).
- At 64 KiB, strided columns gain +0.33 pp AUPRO@5 while losing -1.15 pp Pixel AP; the 40/60 byte split gains +0.31 pp at 64 KiB and +0.20 pp at 128 KiB.

## 5. Hyper-parameter sensitivity and QR control (64 KiB, companion Drive run)

| Parameter | Setting | Bank | KiB | MVTec AUPRO@5 | VisA AUPRO@5 | Dev-27 AUPRO@5 | AUPRO@30 | Pixel AP | I-AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| variance threshold tau | 0.995 (complement tail matches default tau=0.99) | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.36 | 85.43 | 84.40 | 95.94 | 55.19 | 97.32 |
| variance threshold tau | 0.98 | Adapt-LDCT-GPTQ4 | 63.97 | 83.28 | 85.42 | 84.35 | 95.92 | 54.84 | 97.09 |
| variance threshold tau | 0.95 | Adapt-LDCT-GPTQ4 | 63.96 | 81.58 | 82.08 | 81.83 | 94.90 | 49.02 | 95.25 |
| variance threshold tau | 0.90 | Adapt-LDCT-GPTQ4 | 63.96 | 81.76 | 82.08 | 81.92 | 94.93 | 49.14 | 95.28 |
| load-time QR | disabled (-noQR) | Comp-LDCT-GPTQ4-noQR | 63.97 | 83.35 | 85.43 | 84.39 | 95.94 | 55.18 | 97.30 |
| equal-budget INT8 control | 64 KiB (same cap as INT4) | Comp-INT8 ★ | 63.80 | 82.11 | 82.95 | 82.53 | 95.54 | 54.43 | 96.96 |
| GPTQ damping gamma | 0 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.36 | 85.17 | 84.27 | 95.90 | 55.22 | 97.35 |
| GPTQ damping gamma | 1e-4 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.35 | 85.16 | 84.26 | 95.91 | 55.17 | 97.35 |
| GPTQ damping gamma | 1e-3 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.42 | 85.19 | 84.30 | 95.93 | 55.32 | 97.33 |
| GPTQ damping gamma | 0.1 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.34 | 85.35 | 84.34 | 95.94 | 55.07 | 97.33 |
| GPTQ damping gamma | 1 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.28 | 85.28 | 84.28 | 95.90 | 55.04 | 97.28 |
| GPTQ row order | natural | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.38 | 85.11 | 84.24 | 95.93 | 55.19 | 97.30 |
| GPTQ row order | asc | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.38 | 85.29 | 84.34 | 95.91 | 55.26 | 97.36 |

- Companion Drive 100%-train run (same 3,629 MVTec AD + 8,659 VisA full-frame 256x256 protocol): tau=0.995 matches default tau=0.99 (84.40), tau=0.98 holds (84.35), while tau <= 0.95 flips to the PCA side (81.83-81.92). Disabling QR changes AUPRO@5 by -0.01 pp (84.39); gamma in [0, 1] stays in 84.26-84.34 and row order in 84.24-84.34.

## Notes

- Machine-readable CSVs: `benchmark_100pct_results.csv`, `benchmark_100pct_sensitivity.csv`, and `../per_class/benchmark_100pct_per_class.csv`.
