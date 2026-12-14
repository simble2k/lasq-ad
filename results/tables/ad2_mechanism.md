# Why MVTec AD 2 (public) reverses AUPRO: gains by defect size (Stage 5)

| Method | Columns | AUPRO@5 | Small regions | Medium | Large | Pixel AP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-INT8 ★ | full rank | 42.92 | 43.06 | 65.38 | 56.96 | 24.93 |
| Comp-DCT2D-RTN4 | full rank | 42.61 | 42.87 | 66.07 | 56.07 | 24.58 |
| Comp-FP32 | 256k (same columns) | 42.52 | 42.40 | 64.69 | 57.27 | 25.22 |
| Comp-INT8 ★ | 256 KiB | 42.50 | 42.38 | 64.73 | 57.24 | 25.19 |
| PCA-FP32 | 256k (same columns) | 45.03 | 45.19 | 66.40 | 56.36 | 22.58 |
| PCA-INT8 | 256 KiB | 45.03 | 45.18 | 66.40 | 56.36 | 22.58 |
| PCA-FP32 | full rank | 42.94 | 43.08 | 65.34 | 57.00 | 24.96 |

- FP32 rows: unquantized banks with the same columns as the 256 KiB INT8 banks, so quantization is ruled out.
- Truncating the PCA side raises AUPRO on the tiny regions that dominate AD 2 while Pixel AP drops: the detector changes ('detector shift'). The complement banks stay close to the full detector.
- Precision by score bin (ap_bin_*) is in ad2_mechanism.csv.
