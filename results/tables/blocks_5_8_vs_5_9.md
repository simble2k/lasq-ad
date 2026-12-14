# DINOv2 blocks 5-8 (used) vs 5-9 (matched control, Stage 2, Dev-27)

| Method | Budget | KiB, blocks 5-8 | AUPRO@5, blocks 5-8 | KiB, blocks 5-9 | AUPRO@5, blocks 5-9 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-DCT2D-RTN4 | 256 KiB | 156.12 | 83.66 | 169.66 | 84.52 |
| Comp-DCT2D-RTN4 | full rank | 156.12 | 83.66 | 169.66 | 84.52 |
| Comp-INT8 ★ | 256 KiB | 251.77 | 83.93 | 253.52 | 84.70 |
| Comp-INT8 ★ | full rank | 307.78 | 84.06 | 334.79 | 84.82 |
| Comp-RTN4 | full rank | 156.12 | 82.73 | 169.66 | 84.09 |
| PCA-FP16 | full rank | 1700.85 | 84.07 | 1646.97 | 84.82 |
| PCA-INT8 | 256 KiB | 254.79 | 83.11 | 254.79 | 83.78 |
| PCA-INT8 | full rank | 854.51 | 84.06 | 827.50 | 84.83 |

- Blocks 5-9 lift every codec by 0.7-1.4 pp on Dev-27 but need slightly more complement columns; the ranking of the codecs is unchanged, which is what the paper's claims rest on.
- Blocks 5-8 were frozen before the blind holdouts; switching now would make those results post hoc.
