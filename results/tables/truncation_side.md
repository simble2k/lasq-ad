# Without any quantization: which side should be cut to fit the budget? (Stage 6, FP32, Dev-27)

| Columns of | Keep Comp tail: AUPRO@5 | Keep PCA head: AUPRO@5 | Keep Comp tail: Pixel AP | Keep PCA head: Pixel AP |
| :--- | ---: | ---: | ---: | ---: |
| 256 KiB INT8 bank | 83.93 | 83.11 | 56.09 | 52.96 |
| 128 KiB INT8 bank | 83.35 | 81.36 | 56.57 | 50.49 |
| 64 KiB INT8 bank | 81.60 | 77.75 | 56.03 | 45.00 |

- FP32 banks with the same number of columns as the INT8 bank at that budget; full detector = 84.07 AUPRO@5 / 56.02 Pixel AP.
- Dropping PCA directions removes normal variation the residual needs; dropping the high-variance end of the complement keeps the directions in which small defects stand out. The gain comes from the side choice, not from quantization.
