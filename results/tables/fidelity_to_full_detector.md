# How close does each 256 KiB bank stay to the full FP16 detector? (Stage 5)

| Data | Bank | minus | Delta AUPRO@5 (pp) | 95% CI | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Dev-27 | Comp-INT8 ★ @ 256 KiB | PCA-FP16 @ full rank | -0.135 | [-0.199, -0.071] | EQUIV |
| Dev-27 | PCA-INT8 @ 256 KiB | PCA-FP16 @ full rank | -0.971 | [-1.174, -0.764] | LOSS |
| MPDD | Comp-INT8 ★ @ 256 KiB | PCA-FP16 @ full rank | +0.185 | [0.039, 0.331] | EQUIV |
| MPDD | PCA-INT8 @ 256 KiB | PCA-FP16 @ full rank | -5.372 | [-6.077, -4.676] | LOSS |
| MPDD | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -0.842 | [-1.078, -0.612] | LOSS |
| MVTec LOCO | Comp-INT8 ★ @ 256 KiB | PCA-FP16 @ full rank | +0.118 | [0.008, 0.231] | EQUIV |
| MVTec LOCO | PCA-INT8 @ 256 KiB | PCA-FP16 @ full rank | -2.200 | [-2.945, -1.419] | LOSS |
| MVTec LOCO | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -0.095 | [-0.378, 0.189] | EQUIV |
| MVTec LOCO / structural | Comp-INT8 ★ @ 256 KiB | PCA-FP16 @ full rank | +0.217 | [0.094, 0.336] | EQUIV |
| MVTec LOCO / structural | PCA-INT8 @ 256 KiB | PCA-FP16 @ full rank | -3.473 | [-4.238, -2.752] | LOSS |
| MVTec LOCO / structural | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -1.395 | [-1.724, -1.073] | LOSS |
| MVTec LOCO / logical | Comp-INT8 ★ @ 256 KiB | PCA-FP16 @ full rank | +0.186 | [0.037, 0.333] | EQUIV |
| MVTec LOCO / logical | PCA-INT8 @ 256 KiB | PCA-FP16 @ full rank | -2.316 | [-3.340, -1.292] | LOSS |
| MVTec LOCO / logical | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | +0.198 | [-0.178, 0.560] | INCONC |
| MVTec AD 2 public | Comp-INT8 ★ @ 256 KiB | PCA-FP16 @ full rank | -0.427 | [-0.557, -0.300] | INCONC |
| MVTec AD 2 public | PCA-INT8 @ 256 KiB | PCA-FP16 @ full rank | +2.076 | [1.535, 2.631] | WIN |
| MVTec AD 2 public | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -0.318 | [-0.578, -0.063] | INCONC |

- A bank that stays EQUIV to the full detector reproduces it; a large positive or negative delta means the detector itself changed (on AD 2, PCA-INT8 @ 256 KiB moves far above the full detector).
