# MVTec AD without the center crop (full frame, 15 classes)

| Method | Budget | KiB | AUPRO@5 full frame | AUPRO@5 center crop (Dev-27 part) | Pixel AP full frame |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-DCT2D-RTN4 | 64 KiB | 63.97 | 82.92 |  | 63.97 |
| Comp-INT8 ★ | 256 KiB | 250.34 | 83.48 | 81.79 | 63.80 |
| Comp-INT8 ★ | full rank | 313.45 | 83.49 | 81.82 | 63.66 |
| Comp-LDCT-GPTQ4 ★ | 64 KiB | 63.97 | 83.40 | 81.72 | 64.47 |
| Comp-LDCT-GPTQ4 ★ | full rank | 158.97 | 83.44 | 81.76 | 63.56 |
| PCA-FP16 | full rank | 1689.54 | 83.50 | 81.83 | 63.67 |
| PCA-INT8 | 256 KiB | 254.79 | 82.78 | 81.07 | 61.39 |

- The center crop used on Dev-27 removes 14 of 1,891 ground-truth defect regions completely (mean 2.84 % of defect area per class, mvtec_center_crop_gt_loss.csv); full-frame results keep the same ranking.
- Empty center-crop cell = that bank is not part of Stage 8 Table 8.
