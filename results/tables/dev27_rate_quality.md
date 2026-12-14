# Dev-27: AUPRO@5 (%) as the per-class byte budget shrinks

| Method | 16 KiB | 32 KiB | 64 KiB | 128 KiB | 256 KiB | full rank |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ | 76.71 (16) | 81.30 (32) | 83.27 (64) | 83.84 (126) | 83.97 (156) | 83.97 (156) |
| Comp-INT8 ★ | 67.16 (16) | 77.28 (31) | 81.56 (64) | 83.35 (127) | 83.93 (252) | 84.07 (308) |
| Comp-LDCT-RTN4 | 70.25 (16) | 79.76 (32) | 82.67 (64) | 83.50 (126) | 83.66 (156) | 83.66 (156) |
| PCA-LDCT-GPTQ4 | 68.45 (16) | 76.86 (32) | 80.85 (64) | 82.65 (127) | 83.15 (255) | 81.89 (430) |
| PCA-INT8 |  |  | 77.75 (64) | 81.36 (127) | 83.11 (255) | 84.06 (855) |
| PCA-FP16 |  |  | 72.15 (64) | 77.85 (127) | 81.47 (256) | 84.07 (1701) |
| RP-PCA-Tight-FP16 |  |  | 82.52 (63) | 83.53 (127) | 83.76 (255) |  |
| Coreset-PQ16-1NN |  |  | 66.17 (64) | 61.89 (128) | 61.41 (256) |  |
| Coreset-PQ32-1NN |  |  |  | 74.95 (128) | 72.25 (256) |  |
| Coreset-PQ64-1NN |  |  |  |  | 80.51 (256) |  |
| Coreset-INT8-1NN |  |  | 60.62 (64) | 67.96 (128) | 74.24 (255) |  |

- Cell = equal-dataset macro AUPRO@5 in %, with the measured bank size in KiB in parentheses.
- PCA-FP16 full rank (~1.7 MB per class) is the uncompressed reference.
- PCA-INT8 rows come from the Stage 1 run (same protocol); all other rows from Stage 8 Table 8 / 8C.
- Empty cell = not run at that budget.
