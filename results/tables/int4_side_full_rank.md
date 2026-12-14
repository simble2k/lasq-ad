# INT4 at full rank on each side (Stage 6, Dev-27)

| Method | KiB | RMS sin(angle) | AUPRO@5 | Pixel AP |
| :--- | ---: | ---: | ---: | ---: |
| Comp-RTN4 | 156.12 | 0.173 | 82.73 | 54.61 |
| Comp-DCT2D-RTN4 | 156.12 | 0.119 | 83.66 | 55.72 |
| Comp-FP32 | 1219.38 | 0.000 | 84.07 | 56.02 |
| PCA-RTN4 | 430.19 | 0.078 | 82.43 | 54.65 |
| PCA-DCT2D-RTN4 | 430.19 | 0.071 | 83.64 | 55.73 |
| PCA-FP32 | 3400.62 | 0.000 | 84.07 | 56.02 |

- At full rank the PCA side needs ~3x more columns than the complement for the same detector; the rotation helps INT4 on both sides.
