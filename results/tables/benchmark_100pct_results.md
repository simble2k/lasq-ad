# 100%-train full-frame benchmark results (Dev-27, 256x256)

Consolidated benchmark results on 100% of the official normal train splits (3,629 MVTec AD + 8,659 VisA images, full-frame bicubic resize, 256x256 evaluation on Tesla T4; equal-dataset macro = 0.5 x MVTec AD + 0.5 x VisA). Kept strictly separate from the Stage 0-9 (80% build split, center-crop MVTec AD) tables. Ablations on the same protocol live in [benchmark_100pct_ablations.md](benchmark_100pct_ablations.md).

## 1. Main comparison at 64 KiB and full-rank references

| Method | KiB | MVTec AUPRO@5 | VisA AUPRO@5 | Dev-27 AUPRO@5 | Small-AUPRO@5 | Pixel AP | I-AUROC | Ours - method (pp) | 95% Boot CI, verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | 63.97 | 83.35 | 85.43 | 84.39 | 83.82 | 55.07 | 97.36 |  |  |
| Comp-FP32 (same-col oracle) @ 64 KiB | 486.00 | 83.43 | 85.39 | 84.41 | 83.73 | 55.22 | 97.36 | -0.02 | [-0.089, +0.046] EQUIV |
| RP-PCA-Tight-FP16 @ 64 KiB | 63.44 | 82.40 | 85.04 | 83.72 | 83.60 | 51.79 | 96.89 | +0.67 | [+0.397, +0.981] INCONC |
| Comp-LDCT-RTN4 @ 64 KiB | 63.97 | 82.86 | 84.57 | 83.72 | 82.87 | 54.42 | 97.33 | +0.67 | [+0.523, +0.833] WIN |
| Comp-INT8 @ 64 KiB | 63.80 | 82.12 | 82.96 | 82.54 | 80.69 | 54.32 | 96.96 | +1.85 | [+1.448, +2.182] WIN |
| PCA-LDCT-GPTQ4 @ 64 KiB | 63.96 | 81.70 | 82.05 | 81.87 | 81.75 | 48.73 | 95.31 | +2.52 | [+2.122, +2.947] WIN |
| PCA-INT8 @ 64 KiB | 63.79 | 79.56 | 77.80 | 78.68 | 78.17 | 43.72 | 92.98 | +5.71 |  |
| Comp-RTN4 @ 64 KiB | 63.97 | 79.22 | 77.02 | 78.12 | 75.22 | 49.52 | 95.87 | +6.27 | [+5.652, +6.876] WIN |
| PCA-FP16 (full rank ref) | 1689.80 | 83.54 | 86.72 | 85.13 | 85.02 | 54.70 | 97.37 | -0.74 |  |
| Comp-FP16 (full rank, exact dual) | 621.28 | 83.54 | 86.72 | 85.13 | 85.02 | 54.70 | 97.37 | -0.74 |  |
| Comp-INT8 (full rank) | 313.32 | 83.53 | 86.71 | 85.12 | 85.02 | 54.68 | 97.37 | -0.73 |  |
| Comp-LDCT-GPTQ4 ★ (full rank) | 158.90 | 83.52 | 86.74 | 85.13 | 85.11 | 54.63 | 97.36 | -0.74 |  |
| Mahalanobis-LW (full) | 1156.56 | 82.81 | 84.96 | 83.89 | 83.99 | 52.00 | 96.34 | +0.51 |  |
| MeanOnly (fixed floor) | 3.06 | 40.64 | 35.47 | 38.06 | 39.95 | 11.43 | 57.91 | +46.34 |  |
| DiagGauss-LW (fixed floor) | 6.06 | 36.23 | 29.29 | 32.76 | 35.54 | 10.41 | 56.36 | +51.63 |  |

- At 64 KiB, Comp-LDCT-GPTQ4 ★ reaches 84.39 AUPRO@5 (55.07 Pixel AP), WINning vs Comp-INT8 (82.54, +1.85 pp observed / +1.807 pp boot), PCA-LDCT-GPTQ4 (81.87, +2.52 pp / +2.536 pp boot), Comp-LDCT-RTN4 (83.72, +0.67 pp / +0.677 pp boot), and Comp-RTN4 (78.12, +6.27 pp / +6.258 pp boot), while staying EQUIV to its unquantized FP32 same-column oracle (84.41).
- Against RP-PCA-Tight-FP16 @ 64 KiB (83.72 AUPRO@5, 51.79 Pixel AP), the gap is +0.685 pp (INCONC on AUPRO@5, +3.28 pp on Pixel AP, 17/6/4 classes W/T/L).
- At full rank, Comp-LDCT-GPTQ4 ★ (158.90 KiB, 10.6x smaller) and Comp-INT8 (313.32 KiB, 5.4x smaller) are both EQUIV to uncompressed PCA-FP16 (1,689.80 KiB, 85.13 AUPRO@5).

## 2. Rate-quality curve (16 KiB to full rank) and quantization ceiling

| Method | 16 KiB | 32 KiB | 64 KiB | 128 KiB | 256 KiB | full rank |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ | 78.28 (16) | 82.59 (32) | 84.39 (64) | 85.03 (126) | 85.13 (159) | 85.13 (159) |
| Comp-FP32 (same-col oracle) | 77.51 (102) | 82.38 (228) | 84.41 (486) | 85.02 (983) |  |  |
| Comp-INT8 | 68.03 (16) | 78.02 (31) | 82.54 (64) | 84.41 (127) | 85.00 (252) | 85.12 (313) |
| Comp-LDCT-RTN4 | 69.93 (16) | 80.64 (32) | 83.72 (64) | 84.60 (126) |  | 84.74 (159) |
| Comp-RTN4 | 38.25 (16) | 62.82 (32) | 78.12 (64) | 83.25 (126) |  | 83.72 (159) |
| PCA-LDCT-GPTQ4 | 69.42 (16) | 77.93 (32) | 81.87 (64) | 83.72 (127) | 84.29 (255) |  |
| PCA-INT8 |  |  | 78.68 (64) | 82.33 (127) | 84.11 (255) |  |
| RP-PCA-Tight-FP16 | 79.78 (16) | 82.51 (32) | 83.72 (63) | 84.55 (127) | 85.02 (255) |  |
| PCA-FP16 |  |  |  |  |  | 85.13 (1690) |
| Quantization headroom (oracle - GPTQ4) | -0.77 pp | -0.21 pp | +0.02 pp | -0.01 pp |  |  |

- Cell = Dev-27 equal-dataset macro AUPRO@5 (%) with serialized KiB in parentheses.
- Across 16-128 KiB, quantization headroom (FP32 same-column oracle minus Comp-LDCT-GPTQ4 ★) is -0.77 / -0.21 / +0.02 / -0.01 pp: 4-bit GPTQ introduces essentially zero localization loss.

## 3. Cross-backbone side comparison at 64 KiB

| Backbone | Scales | Bank | Budget | KiB | MVTec AUPRO@5 | VisA AUPRO@5 | Dev-27 AUPRO@5 | Pixel AP | I-AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv2-B/14-reg4 | 392+784 | PCA-FP16 | full rank | 1689.80 | 83.54 | 86.72 | 85.13 | 54.70 | 97.37 |
| DINOv2-B/14-reg4 | 392+784 | Comp-LDCT-GPTQ4 ★ | 64 KiB | 63.97 | 83.35 | 85.43 | 84.39 | 55.07 | 97.36 |
| DINOv2-B/14-reg4 | 392+784 | PCA-LDCT-GPTQ4 | 64 KiB | 63.96 | 81.70 | 82.05 | 81.87 | 48.73 | 95.31 |
| DINOv2-S/14-reg4 | 392+784 | PCA-FP16 | full rank | 441.04 | 81.97 | 83.50 | 82.73 | 51.74 | 96.43 |
| DINOv2-S/14-reg4 | 392+784 | Comp-LDCT-GPTQ4 ★ | 64 KiB | 36.76 | 81.98 | 83.28 | 82.63 | 51.69 | 96.38 |
| DINOv2-S/14-reg4 | 392+784 | Adapt-LDCT-GPTQ4 | 64 KiB | 36.76 | 81.98 | 83.28 | 82.63 | 51.69 | 96.38 |
| DINOv2-S/14-reg4 | 392+784 | PCA-LDCT-GPTQ4 | 64 KiB | 63.91 | 81.32 | 82.53 | 81.93 | 50.48 | 96.24 |
| CLIP ViT-B/16 | 224 | PCA-FP16 | full rank | 877.25 | 70.71 | 58.85 | 64.78 | 39.93 | 93.00 |
| CLIP ViT-B/16 | 224 | Comp-LDCT-GPTQ4 ★ | 64 KiB | 61.32 | 70.58 | 58.94 | 64.76 | 39.80 | 92.99 |
| CLIP ViT-B/16 | 224 | Adapt-LDCT-GPTQ4 | 64 KiB | 61.32 | 70.58 | 58.94 | 64.76 | 39.80 | 92.99 |
| CLIP ViT-B/16 | 224 | PCA-LDCT-GPTQ4 | 64 KiB | 63.72 | 72.22 | 59.96 | 66.09 | 41.86 | 93.29 |
| WideResNet-50 | 224 | PCA-FP16 | full rank | 2548.99 | 61.72 | 56.85 | 59.28 | 39.39 | 91.85 |
| WideResNet-50 | 224 | Comp-LDCT-GPTQ4 ★ | 64 KiB | 63.56 | 54.42 | 51.12 | 52.77 | 32.28 | 87.11 |
| WideResNet-50 | 224 | Adapt-LDCT-GPTQ4 | 64 KiB | 63.56 | 56.87 | 50.41 | 53.64 | 34.63 | 87.26 |
| WideResNet-50 | 224 | PCA-LDCT-GPTQ4 | 64 KiB | 63.55 | 59.50 | 49.11 | 54.31 | 39.26 | 88.50 |

- DINOv2-B/14 rows come from the Kaggle 100%-train run; DINOv2-S/14, CLIP ViT-B/16, and WideResNet-50 come from the companion Drive 100%-train run under the identical 100%-train full-frame 256x256 protocol.
- On DINOv2-S/14 (392+784, blocks 5-8), the full-rank complement fits in 36.76 KiB (12x smaller than PCA-FP16 at 441.04 KiB), matches PCA-FP16 (82.63 vs 82.73), and beats PCA-LDCT-GPTQ4 (81.93).
- On CLIP ViT-B/16 (66.09 vs 64.76) and WideResNet-50 (54.31 vs 52.77), the PCA side wins under 64 KiB truncation, confirming the complement advantage is specific to high-effective-rank backbones like DINOv2.

## 4. Statistical inference across 17 headline contrasts (AUPRO@5)

| A | B | Boot delta (pp) | 95% Boot CI | Verdict | Class BCa 95% CI | Holm p | W/T/L |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | +0.685 | [+0.397, +0.981] | INCONC | [-0.161, +1.188] | 0.3456 | 17/6/4 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-RTN4 @ 64 KiB | +0.677 | [+0.523, +0.833] | WIN | [+0.236, +1.242] | 0.1224 | 9/15/3 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-RTN4 @ 64 KiB | +6.258 | [+5.652, +6.876] | WIN | [+3.801, +9.529] | 0.0017 | 20/5/2 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-INT8 @ 64 KiB | +1.807 | [+1.448, +2.182] | WIN | [+1.182, +2.742] | 0.0017 | 21/2/4 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-LDCT-GPTQ4 @ 64 KiB | +2.536 | [+2.122, +2.947] | WIN | [+0.679, +4.286] | 0.1143 | 16/6/5 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-FP32 @ 64 KiB | -0.021 | [-0.089, +0.046] | EQUIV | [-0.085, +0.071] | 1.0000 | 1/26/0 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ (fusion 0.5/0.5) @ 64 KiB | +0.360 | [+0.304, +0.416] | EQUIV | [+0.234, +0.511] | 0.0017 | 8/19/0 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ [784] @ 64 KiB | -0.377 | [-0.632, -0.118] | INCONC | [-1.248, +0.314] | 1.0000 | 6/6/15 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ [392+518] @ 64 KiB | +1.648 | [+1.353, +1.953] | WIN | [+1.203, +2.245] | 0.0017 | 24/2/1 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ [518+784] @ 64 KiB | -0.353 | [-0.515, -0.189] | INCONC | [-0.706, -0.062] | 0.3059 | 4/11/12 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ [blocks 1-4] @ 64 KiB | +14.585 | [+13.625, +15.554] | WIN | [+10.725, +20.706] | 0.0017 | 23/0/4 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ [blocks 5-9] @ 64 KiB | -0.913 | [-1.191, -0.644] | LOSS | [-1.492, -0.407] | 0.0350 | 3/9/15 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ [blocks 8-11] @ 64 KiB | +0.862 | [+0.348, +1.385] | INCONC | [-0.279, +2.224] | 0.8519 | 17/1/9 |
| Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.001 | [-0.035, +0.033] | EQUIV | [-0.036, +0.035] | 1.0000 | 0/27/0 |
| Comp-INT8 @ full rank | PCA-FP16 @ full rank | -0.008 | [-0.013, -0.004] | EQUIV | [-0.017, -0.000] | 0.4774 | 0/27/0 |
| Comp-LDCT-GPTQ4 ★ @ 16 KiB | Comp-LDCT-RTN4 @ 16 KiB | +8.362 | [+7.658, +9.069] | WIN | [+6.705, +10.774] | 0.0017 | 24/1/2 |
| Comp-LDCT-GPTQ4 ★ @ 16 KiB | Comp-INT8 @ 16 KiB | +10.221 | [+9.484, +10.977] | WIN | [+8.180, +12.227] | 0.0017 | 27/0/0 |

- Boot = 10,000-resample paired image-cluster bootstrap with a +/-0.50 pp equivalence margin; Class = stratified class-level BCa 95% CI, Holm-adjusted sign-flip p-value, and per-class W/T/L over all 27 Dev-27 classes.
- The single LOSS row (blocks 5-8 vs 5-9) compares Comp-LDCT-GPTQ4 against itself on a deeper feature layer that lifts uncompressed PCA-FP16 (+0.70 pp) and every codec alike; blocks 5-8 were retained to preserve the pre-locked blind holdout protocol.

## Notes

- Machine-readable CSVs: `benchmark_100pct_results.csv` (all 92 Kaggle arms), `benchmark_100pct_contrasts.csv`, `benchmark_100pct_cross_backbone.csv`, and `../per_class/benchmark_100pct_per_class.csv`.
