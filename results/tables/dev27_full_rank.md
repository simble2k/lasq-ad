# Dev-27 at full rank: same detector, far fewer bytes

| Method | KiB | Size saved vs PCA-FP16 | AUPRO@5 | Delta vs PCA-FP16 (pp) | Pixel AP | I-AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA-FP16 | 1700.85 | 0.0% | 84.07 | +0.00 | 56.02 | 97.43 |
| PCA-INT8 | 854.51 | 49.8% | 84.06 | -0.00 | 56.01 | 97.43 |
| Comp-INT8 ★ | 307.78 | 81.9% | 84.07 | -0.00 | 56.02 | 97.42 |
| Comp-LDCT-GPTQ4 ★ | 156.12 | 90.8% | 83.97 | -0.10 | 55.90 | 97.39 |
| Comp-LDCT-RTN4 | 156.12 | 90.8% | 83.66 | -0.41 | 55.55 | 97.44 |

- Full rank = every direction of the tau = 0.99 split is kept; storing the complement needs ~3-4x fewer columns.
- PCA-INT8 row: Stage 1 run; other rows: Stage 8 Table 8.
