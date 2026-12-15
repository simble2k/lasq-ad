# Few normal images to build the bank (Dev-27, AUPRO@5, mean ± SD over 3 random subsets)

| Run | Method | Budget | N = 16 | N = 64 | N = 128 | All images |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 3 | Comp-DCT2D-RTN4 | 64 KiB | 81.79 ± 0.30 | 82.31 ± 0.48 | 82.56 ± 0.17 |  |
| Stage 3 | Comp-DCT2D-RTN4 | full rank | 82.81 ± 0.22 | 83.54 ± 0.15 | 83.63 ± 0.13 |  |
| Stage 3 | Comp-INT8 ★ | 64 KiB | 80.74 ± 0.35 | 81.37 ± 0.16 | 81.53 ± 0.03 | 81.56 |
| Stage 3 | Comp-INT8 ★ | 256 KiB | 82.86 ± 0.20 | 83.58 ± 0.11 | 83.78 ± 0.06 | 83.93 |
| Stage 3 | Comp-INT8 ★ | full rank | 83.07 ± 0.25 | 83.76 ± 0.15 | 83.95 ± 0.05 | 84.07 |
| Stage 3 | PCA-INT8 | 256 KiB | 82.51 ± 0.25 | 82.95 ± 0.07 | 83.04 ± 0.02 | 83.11 |
| Stage 3 | PCA-INT8 | full rank | 83.07 ± 0.24 | 83.76 ± 0.15 | 83.95 ± 0.05 | 84.06 |
| Stage 8 | Comp-INT8 ★ | full rank | 83.29 ± 0.29 | 83.92 ± 0.10 | 84.02 ± 0.02 | 84.07 |
| Stage 8 | Comp-LDCT-GPTQ4 ★ | 64 KiB | 82.63 ± 0.37 | 83.20 ± 0.05 | 83.24 ± 0.07 | 83.27 |
| Stage 8 | Comp-LDCT-GPTQ4 ★ | full rank | 83.28 ± 0.29 | 83.88 ± 0.07 | 83.96 ± 0.01 | 83.97 |
| Stage 8 | Comp-LDCT-RTN4 | 64 KiB | 82.10 ± 0.30 | 82.57 ± 0.11 | 82.70 ± 0.21 | 82.67 |

- N = number of defect-free images per class used to fit the PCA; the last column uses every training image (Stage 8 Table 8, except PCA-INT8 from Stage 1 under the same protocol).
- Stage 9 low-N stress test with N = 8 / 16 / 32 on 6 classes (mvtec_ad: bottle, cable, screw; visa: candle, macaroni2, pcb3) is in robustness_nbuild.csv.
