# Stage 7 post-lock checks on the holdout sets (NOT BLIND), AUPRO@5

| Data | PCA-FP16 full | Comp-LDCT-GPTQ4 ★ full | Comp-DCT2D-RTN4 @64 KiB | Comp-LDCT-GPTQ4 ★ @64 KiB |
| :--- | ---: | ---: | ---: | ---: |
| MPDD | 87.88 | 87.64 | 86.00 | 87.47 |
| MVTec AD 2 | 42.94 | 42.90 | 39.05 | 40.13 |
| MVTec LOCO | 42.20 | 42.08 | 42.05 | 42.28 |
| MVTec LOCO / logical | 28.34 | 28.24 | 28.77 | 28.74 |
| MVTec LOCO / structural | 78.39 | 78.14 | 76.76 | 78.29 |

- NOT BLIND: these sets had already been opened in Stage 4, so the rows are a consistency check, not evidence.
- Bootstrap of Comp-LDCT-GPTQ4 against Comp-DCT2D-RTN4 / PCA-FP16 is in postlock_stage7_bootstrap.csv.
