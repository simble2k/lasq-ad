# How to split the budget between the two scales, and which complement columns to keep (Stage 6)

| Method | Budget | Byte split | Columns kept | Mean cols 392 | Mean cols 784 | AUPRO@5 | Pixel AP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-DCT2D-RTN4 | 64 KiB | equal bytes per scale (default) | contiguous | 80.0 | 80.0 | 82.69 | 55.84 |
| Comp-DCT2D-RTN4 | 64 KiB | equal bytes per scale (default) | strided | 80.0 | 80.0 | 83.26 | 54.95 |
| Comp-DCT2D-RTN4 | 64 KiB | bytes in the 0.4/0.6 fusion ratio | contiguous | 64.0 | 96.0 | 82.89 | 55.71 |
| Comp-DCT2D-RTN4 | 64 KiB | bytes proportional to each scale's rank | contiguous | 74.5 | 84.5 | 82.71 | 55.90 |
| Comp-DCT2D-RTN4 | 64 KiB | spectral-optimal split | contiguous | 0.3 | 159.7 | 83.13 | 54.33 |
| Comp-DCT2D-RTN4 | 128 KiB | equal bytes per scale (default) | contiguous | 160.8 | 163.5 | 83.56 | 55.58 |
| Comp-DCT2D-RTN4 | 128 KiB | equal bytes per scale (default) | strided | 160.8 | 163.5 | 83.64 | 55.68 |
| Comp-DCT2D-RTN4 | 128 KiB | bytes in the 0.4/0.6 fusion ratio | contiguous | 134.6 | 192.4 | 83.80 | 55.79 |
| Comp-DCT2D-RTN4 | 128 KiB | bytes proportional to each scale's rank | contiguous | 153.0 | 173.8 | 83.61 | 55.66 |
| Comp-DCT2D-RTN4 | 128 KiB | spectral-optimal split | contiguous | 112.7 | 214.3 | 83.58 | 55.76 |
| Comp-INT8 ★ | 64 KiB | equal bytes per scale (default) | contiguous | 40.0 | 40.0 | 81.59 | 55.98 |
| Comp-INT8 ★ | 64 KiB | equal bytes per scale (default) | strided | 40.0 | 40.0 | 82.34 | 54.60 |
| Comp-INT8 ★ | 128 KiB | equal bytes per scale (default) | contiguous | 82.0 | 82.0 | 83.35 | 56.56 |
| Comp-INT8 ★ | 128 KiB | equal bytes per scale (default) | strided | 82.0 | 82.0 | 83.59 | 55.44 |

- contiguous = the lowest-variance tail of the spectrum (default); strided = evenly spaced complement directions.
- At 64 KiB strided columns or a spectral-optimal split raise AUPRO@5 by up to ~0.6-0.75 pp but lower Pixel AP by ~1-1.5 pp; the pre-registered (exploratory) bootstrap is INCONC at 64 KiB and EQUIV at 128 KiB (contrasts_dev27.md), so the simplest rule (equal split, contiguous tail) was kept.
- Stage 1 rows (rank-proportional split, strided, side forced to Comp) are in column_allocation.csv.
