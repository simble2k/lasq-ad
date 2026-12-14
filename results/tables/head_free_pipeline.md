# Do extra heads help? (Stage 2, Dev-27, Comp-DCT2D-RTN4 at full rank)

| Pipeline variant | DINOv2 blocks | KiB (bank + head) | Head KiB | AUPRO@5 | Pixel AP |
| :--- | ---: | ---: | ---: | ---: | ---: |
| head-free (as used) | 5-8 | 156.12 | 0.00 | 83.66 | 55.72 |
| no blur | 5-8 | 156.12 | 0.00 | 83.63 | 55.39 |
| + spatial calibration (alpha 0) | 5-8 | 156.24 | 0.01 | 83.76 | 57.01 |
| + spatial calibration (alpha 0.16) | 5-8 | 157.77 | 1.53 | 83.62 | 56.66 |
| + global image head (deep) | 5-8 | 180.40 | 24.06 | 83.66 | 55.72 |
| + global image head (deep + early) | 5-8 | 198.58 | 42.08 | 83.66 | 55.72 |
| + spatial calibration (alpha 0) + K-means context head | 5-8 | 288.83 | 132.20 | 84.30 | 57.63 |
| + spatial calibration (alpha 0.16) + K-means context head | 5-8 | 291.88 | 135.25 | 84.11 | 57.22 |
| head-free (as used) | 5-9 | 169.66 | 0.00 | 84.52 | 56.26 |
| + spatial calibration (alpha 0) | 5-9 | 169.78 | 0.01 | 84.57 | 57.46 |

- All rows use the first INT4 codec (Comp-DCT2D-RTN4) at full rank; only the post-processing heads change.
- A K-means context head adds ~0.6 pp AUPRO but almost doubles the bytes; spatial calibration and global heads change AUPRO by 0.1 pp or less. The head-free pipeline was kept so the comparison isolates the codec.
- Blocks 5-9 score higher on Dev-27 than blocks 5-8; blocks 5-8 were fixed by the protocol before this ablation (see blocks_5_8_vs_5_9.md) and kept for all later stages.
