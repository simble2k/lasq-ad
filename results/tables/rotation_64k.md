# Rotations spread outliers before INT4 rounding (Stage 6, Dev-27, 64 KiB)

| Method | Budget | KiB | Peak/L2 (max) | RMS sin(angle) | AUPRO@5 | Pixel AP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-FP32 | 64 KiB | 486.00 | 0.955 | 0.000 | 83.35 | 56.61 |
| Comp-DCT2D-RTN4 | 64 KiB | 63.97 | 0.164 | 0.130 | 82.69 | 55.84 |
| Comp-Haar-RTN4 | 64 KiB | 63.97 | 0.164 | 0.130 | 82.68 | 56.01 |
| Comp-LDCT-RTN4 | 64 KiB | 63.97 | 0.160 | 0.128 | 82.62 | 55.85 |
| Comp-RDCT-RTN4 | 64 KiB | 63.97 | 0.333 | 0.233 | 79.84 | 53.21 |
| Comp-RTN4 | 64 KiB | 63.97 | 0.955 | 0.243 | 77.25 | 50.41 |

- Peak/L2 = largest |entry| / column norm of the rotated basis (lower = fewer outliers).
- RMS sin(angle) = subspace error of the decoded bank vs the exact basis.
- Any orthogonal LEFT rotation (DCT or random Haar) gives the gain; a right-only DCT does not spread entries.
