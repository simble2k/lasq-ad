# Blind holdouts (Stage 4, full-frame): AUPRO@5 (%)

| Dataset | PCA-FP16 full | Comp-INT8 ★ full | PCA-INT8 @256 KiB | Comp-INT8 ★ @256 KiB | Comp-RTN4 @64 KiB | Comp-DCT2D-RTN4 @64 KiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPDD (6 classes) | 87.88 | 87.87 | 82.49 | 88.07 | 79.18 | 86.00 |
| MVTec LOCO (5 classes) | 42.20 | 42.16 | 40.00 | 42.31 | 35.29 | 42.05 |
| MVTec LOCO / structural (5 classes) | 78.39 | 78.36 | 74.91 | 78.60 | 65.33 | 76.76 |
| MVTec LOCO / logical (5 classes) | 28.34 | 28.31 | 26.04 | 28.52 | 22.71 | 28.77 |
| MVTec AD 2 public test (8 classes) | 42.94 | 42.92 | 45.03 | 42.50 | 36.36 | 39.05 |
| BTAD (3 classes) | 65.37 | 65.38 | 65.54 | 65.21 | 61.83 | 65.26 |

- Mean over the classes of each dataset; banks and protocol locked before the test sets were opened.
- These Stage 4 runs predate Comp-LDCT-GPTQ4; its holdout numbers are in external_64k.md (Stage 8).
- MVTec AD 2 = public test split. BTAD is a descriptive re-check (3 classes, no bootstrap).
- Bootstrap verdicts for every pair are in contrasts_holdouts.md.
