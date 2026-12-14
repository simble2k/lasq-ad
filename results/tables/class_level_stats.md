# Class-level statistics on Dev-27 (27 classes as the unit, AUPRO@5)

| A | B | Mean A - B (pp) | BCa 95% CI | Sign-flip p | Classes W/T/L |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-RTN4 @ 64 KiB | +0.60 | [0.28, 0.99] | 0.0024 | 11/14/2 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-INT8 ★ @ 64 KiB | +1.70 | [1.05, 2.62] | 0.0001 | 19/5/3 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-LDCT-RTN4 @ 64 KiB | +2.20 | [0.51, 3.83] | 0.0154 | 18/3/6 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-LDCT-Clip4 @ 64 KiB | +2.17 | [0.43, 3.78] | 0.0138 | 17/4/6 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-LDCT-GPTQ4 @ 64 KiB | +2.42 | [0.61, 4.20] | 0.0143 | 17/4/6 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP32 @ 64 KiB | +2.03 | [0.38, 3.52] | 0.0209 | 17/4/6 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4-EigW @ 64 KiB | -0.08 | [-0.28, 0.11] | 0.4460 | 2/22/3 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | MeanOnly @ fixed | +46.46 | [39.54, 52.98] | 0.0001 | 27/0/0 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | DiagGauss-LW @ fixed | +51.82 | [43.69, 58.81] | 0.0001 | 27/0/0 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Mahalanobis-LW @ full rank | -0.29 | [-1.31, 0.23] | 0.5416 | 8/8/11 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Coreset-INT8-1NN @ 64 KiB | +22.65 | [18.18, 27.22] | 0.0001 | 26/0/1 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Coreset-PQ16-1NN @ 64 KiB | +17.10 | [12.46, 22.05] | 0.0001 | 25/0/2 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-FP16 @ 64 KiB | +2.48 | [1.43, 3.51] | 0.0002 | 23/1/3 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ [784 only] @ 64 KiB | -0.44 | [-1.34, 0.22] | 0.2936 | 6/8/13 |
| Comp-INT8 ★ @ 256 KiB | Coreset-INT8-1NN @ 256 KiB | +9.70 | [7.43, 11.97] | 0.0001 | 24/1/2 |
| Comp-INT8 ★ @ 256 KiB | Coreset-PQ64-1NN @ 256 KiB | +3.42 | [2.09, 5.08] | 0.0003 | 20/2/5 |
| Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.10 | [-0.16, -0.04] | 0.0042 | 0/27/0 |
| Comp-LDCT-GPTQ4 ★ @ full rank | Mahalanobis-LW @ full rank | +0.42 | [-0.14, 1.04] | 0.2062 | 12/8/7 |
| Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | -0.00 | [-0.01, 0.01] | 0.9189 | 0/27/0 |

- Treats each class as one observation (complements the image-level bootstrap). W/T/L = classes where A wins / ties / loses by more than 0.50 pp. Pixel AP versions of every row are in class_level_stats.csv.
