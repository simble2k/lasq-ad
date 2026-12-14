# Is the load-time QR needed? (Stage 5, MVTec AD 2 public split)

| Method | Budget | AUPRO@5 with QR | without QR | Difference (pp) | Orthonormality error without QR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-DCT2D-RTN4 | 64 KiB | 39.05 | 39.01 | +0.04 | 0.606 |
| Comp-DCT2D-RTN4 | 256 KiB | 42.61 | 42.62 | -0.01 | 1.426 |
| Comp-DCT2D-RTN4 | full rank | 42.61 | 42.62 | -0.01 | 1.426 |
| Comp-INT8 ★ | 64 KiB | 37.19 | 37.18 | +0.00 | 0.058 |
| Comp-INT8 ★ | 256 KiB | 42.50 | 42.50 | -0.00 | 0.134 |
| Comp-INT8 ★ | full rank | 42.92 | 42.92 | -0.00 | 0.147 |
| Comp-RTN4 | 64 KiB | 36.36 | 36.90 | -0.54 | 1.394 |
| Comp-RTN4 | 256 KiB | 42.85 | 42.73 | +0.12 | 2.205 |
| Comp-RTN4 | full rank | 42.85 | 42.73 | +0.12 | 2.205 |
| PCA-INT8 | 64 KiB | 44.93 | 44.93 | +0.00 | 0.026 |
| PCA-INT8 | 256 KiB | 45.03 | 45.03 | +0.00 | 0.082 |
| PCA-INT8 | full rank | 42.94 | 42.93 | +0.01 | 0.262 |

- Orthonormality error = ||Q^T Q - I||_F (largest over the two scales), averaged over the 8 classes; it is 0 with QR.
- Quantization leaves the basis non-orthonormal, most for INT4 without rotation; QR removes that at load time (~1 ms, 0 bytes) so the complement score is a true squared distance. AUPRO changes by <= 0.12 pp except for the unrotated Comp-RTN4 at 64 KiB (-0.54 pp with QR on this split).
