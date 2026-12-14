# Total memory for many product types (SKUs), MiB

| SKUs | DINOv2 backbone (shared) | PCA-FP16 @ full rank | Comp-INT8 ★ @ full rank | Comp-INT8 ★ @ 256 KiB | Comp-LDCT-GPTQ4 ★ @ full rank | Comp-LDCT-GPTQ4 ★ @ 64 KiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 124.58 | 126.24 | 124.88 | 124.82 | 124.73 | 124.64 |
| 10 | 124.58 | 141.19 | 127.58 | 127.03 | 126.10 | 125.20 |
| 100 | 124.58 | 290.67 | 154.63 | 149.16 | 139.82 | 130.82 |
| 1000 | 124.58 | 1785.56 | 425.14 | 370.45 | 277.04 | 187.05 |
| 5000 | 124.58 | 8429.51 | 1627.41 | 1353.92 | 886.88 | 436.93 |

- Backbone weights are shared; every SKU adds one bank. Totals include the backbone.
