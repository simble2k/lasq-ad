# Which part matters? Rotation x INT4 quantizer at 64 KiB (Dev-27)

| Rotation before INT4 | RTN (round-to-nearest) | Clip (MSE-optimal scale) | GPTQ (covariance-aware) |
| :--- | ---: | ---: | ---: |
| none | 77.41 / 50.48 | not run | 82.21 / 54.72 |
| 2D DCT | 82.60 / 55.91 | not run | 83.37 / 56.49 |
| left DCT | 82.67 / 55.90 | 82.97 / 56.21 | 83.27 / 56.41 |

- Cell = AUPRO@5 / Pixel AP (%), equal-dataset macro; all banks store the PCA complement and cost the same bytes.
- Left DCT + GPTQ = Comp-LDCT-GPTQ4 (ours); left DCT + RTN = Comp-LDCT-RTN4; 2D DCT + RTN = Comp-DCT2D-RTN4; none + RTN = Comp-RTN4.
- Variants also in the CSV: diag(H)-weighted clip, Hessian off-diagonal x0.5, MSE-clip scales + GPTQ.
