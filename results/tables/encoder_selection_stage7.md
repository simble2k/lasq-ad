# How the INT4 codec was chosen (Stage 7, Dev-27)

| Method | Budget | KiB | AUPRO@5 | Pixel AP | vs Comp-DCT2D-RTN4: delta [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ | 64 KiB | 63.97 | 83.17 | 56.34 | 0.488 [0.321, 0.652] |
| Comp-LDCT-Clip4 | 64 KiB | 63.97 | 82.90 | 56.20 | 0.216 [0.048, 0.382] |
| Comp-DCT2D-RTN4 | 64 KiB | 63.97 | 82.69 | 55.84 |  |
| Comp-LDCT-RTN4 | 64 KiB | 63.97 | 82.62 | 55.85 | -0.067 [-0.286, 0.147] |
| Comp-INT8-noQR | 64 KiB | 63.80 | 81.59 | 55.98 |  |
| Comp-INT8 ★ | 64 KiB | 63.80 | 81.59 | 55.98 |  |
| PCA-FP16 | full rank | 1700.85 | 84.07 | 56.02 |  |
| Comp-INT8 ★ | full rank | 307.78 | 84.06 | 56.02 |  |
| Comp-INT8-noQR | full rank | 307.78 | 84.06 | 56.02 |  |
| Comp-LDCT-GPTQ4 ★ | full rank | 156.12 | 83.98 | 55.88 | 0.325 [0.242, 0.409] |
| Comp-LDCT-Clip4 | full rank | 156.12 | 83.85 | 55.76 | 0.191 [0.117, 0.266] |
| Comp-LDCT-RTN4 | full rank | 156.12 | 83.69 | 55.52 | 0.025 [-0.066, 0.115] |
| Comp-DCT2D-RTN4 | full rank | 156.12 | 83.66 | 55.72 |  |

- Pre-registered gates compared candidate INT4 codecs against the first one (Comp-DCT2D-RTN4); only Comp-LDCT-GPTQ4 passed all of them and was locked.
- This run used batch 4 on the L4 GPU; Stage 8 (batch 8) gives 83.27 for the same bank at 64 KiB.
- Comp-INT8-noQR = Comp-INT8 without the load-time QR (control).
