# Statistical contrasts on blind / external datasets

| Run | Data | Metric | A | B | A - B (pp) | CI | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-INT8 @ full rank | -0.017 | [-0.038, 0.005] | EQUIV |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | -0.014 | [-0.028, -0.000] | EQUIV |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | PCA-INT8 @ 256 KiB | 5.556 | [4.792, 6.351] | WIN |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-INT8 ★ @ 128 KiB | PCA-INT8 @ 128 KiB | 10.155 | [8.880, 11.442] | WIN |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-INT8 ★ @ 64 KiB | PCA-INT8 @ 64 KiB | 14.785 | [13.010, 16.590] | WIN |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-RTN4 @ full rank | 2.462 | [1.929, 3.024] | WIN |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -0.842 | [-1.078, -0.612] | LOSS |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | PCA-INT8 @ 128 KiB | 9.259 | [8.189, 10.323] | WIN |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | Comp-RTN4 @ 128 KiB | 2.542 | [1.844, 3.276] | WIN |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-INT8 ★ @ 64 KiB | -0.040 | [-0.888, 0.791] | INCONC |
| Stage 4 (blind) | MPDD | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 6.775 | [5.488, 8.109] | WIN |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-INT8 @ full rank | -0.045 | [-0.068, -0.022] | EQUIV |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | -0.031 | [-0.047, -0.014] | EQUIV |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | PCA-INT8 @ 256 KiB | 2.318 | [1.508, 3.102] | WIN |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-INT8 ★ @ 128 KiB | PCA-INT8 @ 128 KiB | 4.877 | [3.480, 6.175] | WIN |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-INT8 ★ @ 64 KiB | PCA-INT8 @ 64 KiB | 8.978 | [6.895, 10.895] | WIN |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-RTN4 @ full rank | 0.615 | [0.148, 1.088] | INCONC |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -0.095 | [-0.378, 0.189] | EQUIV |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | PCA-INT8 @ 128 KiB | 4.523 | [3.620, 5.399] | WIN |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | Comp-RTN4 @ 128 KiB | 0.526 | [-0.010, 1.066] | INCONC |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-INT8 ★ @ 64 KiB | -0.455 | [-1.354, 0.541] | INCONC |
| Stage 4 (blind) | MVTec LOCO | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 6.745 | [5.421, 8.051] | WIN |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-INT8 @ full rank | -0.014 | [-0.039, 0.010] | EQUIV |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | -0.027 | [-0.043, -0.011] | EQUIV |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | PCA-INT8 @ 256 KiB | 3.690 | [2.963, 4.473] | WIN |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-INT8 ★ @ 128 KiB | PCA-INT8 @ 128 KiB | 7.508 | [6.448, 8.599] | WIN |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-INT8 ★ @ 64 KiB | PCA-INT8 @ 64 KiB | 12.436 | [10.846, 14.075] | WIN |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-RTN4 @ full rank | 1.999 | [1.432, 2.582] | WIN |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -1.395 | [-1.724, -1.073] | LOSS |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | PCA-INT8 @ 128 KiB | 6.613 | [5.649, 7.596] | WIN |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | Comp-RTN4 @ 128 KiB | 2.965 | [2.266, 3.657] | WIN |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-INT8 ★ @ 64 KiB | 0.069 | [-0.753, 0.919] | INCONC |
| Stage 4 (blind) | MVTec LOCO / structural | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 11.423 | [9.976, 12.904] | WIN |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-INT8 @ full rank | -0.051 | [-0.081, -0.022] | EQUIV |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | -0.027 | [-0.048, -0.006] | EQUIV |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | PCA-INT8 @ 256 KiB | 2.502 | [1.427, 3.573] | WIN |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-INT8 ★ @ 128 KiB | PCA-INT8 @ 128 KiB | 5.360 | [3.673, 7.042] | WIN |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-INT8 ★ @ 64 KiB | PCA-INT8 @ 64 KiB | 9.859 | [7.650, 12.104] | WIN |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-RTN4 @ full rank | 0.576 | [-0.013, 1.183] | INCONC |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | 0.198 | [-0.178, 0.560] | INCONC |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | PCA-INT8 @ 128 KiB | 4.670 | [3.512, 5.825] | WIN |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | Comp-RTN4 @ 128 KiB | 0.219 | [-0.477, 0.925] | INCONC |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-INT8 ★ @ 64 KiB | -1.215 | [-2.187, -0.228] | INCONC |
| Stage 4 (blind) | MVTec LOCO / logical | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 6.070 | [4.338, 7.818] | WIN |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-INT8 @ full rank | -0.026 | [-0.052, -0.001] | EQUIV |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | -0.025 | [-0.051, -0.000] | EQUIV |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | PCA-INT8 @ 256 KiB | -2.503 | [-3.117, -1.905] | LOSS |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-INT8 ★ @ 128 KiB | PCA-INT8 @ 128 KiB | -4.497 | [-5.406, -3.597] | LOSS |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-INT8 ★ @ 64 KiB | PCA-INT8 @ 64 KiB | -7.706 | [-9.219, -6.240] | LOSS |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-RTN4 @ full rank | -0.226 | [-0.652, 0.191] | INCONC |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -0.318 | [-0.578, -0.063] | INCONC |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | PCA-INT8 @ 128 KiB | -2.222 | [-2.952, -1.504] | LOSS |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | Comp-RTN4 @ 128 KiB | 0.561 | [0.073, 1.044] | INCONC |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-INT8 ★ @ 64 KiB | 1.860 | [1.133, 2.585] | WIN |
| Stage 4 (blind) | MVTec AD 2 / test_public | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 2.669 | [1.778, 3.585] | WIN |
| Stage 8 (pre-locked, K=3) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-RTN4 @ 64 KiB | 0.492 | [0.143, 0.929] | WIN |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-INT8 ★ @ 64 KiB | 0.247 | [-0.156, 0.631] | INCONC |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-LDCT-Clip4 @ 64 KiB | 0.948 | [0.459, 1.512] | INCONC |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-LDCT-GPTQ4 @ 64 KiB | 1.020 | [0.495, 1.626] | INCONC |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | DiagGauss-LW @ fixed | 31.664 | [27.709, 35.637] | WIN |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Mahalanobis-LW @ fixed | 0.337 | [-0.057, 0.786] | INCONC |
| Stage 8 (pre-locked, K=3) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Coreset-INT8-1NN @ 64 KiB | 9.547 | [6.042, 13.891] | WIN |
| Stage 8 (pre-locked, K=3) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Coreset-PQ16-1NN @ 64 KiB | 4.839 | [2.806, 7.398] | WIN |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-FP16 @ 64 KiB | 3.103 | [1.729, 4.783] | WIN |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ [784 only] @ 64 KiB | 1.473 | [0.570, 2.687] | WIN |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | 0.054 | [-0.015, 0.128] | EQUIV |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | -0.012 | [-0.026, -0.000] | EQUIV |
| Stage 8 (pre-locked, secondary) | KolektorSDD2 | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | Coreset-PQ64-1NN @ 256 KiB | 0.896 | [0.013, 2.073] | INCONC |
| Stage 8C | MPDD | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | -0.418 | [-0.797, -0.045] | INCONC |
| Stage 8C | MPDD | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.253 | [-0.320, -0.187] | EQUIV |
| Stage 8C | MPDD | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | 3.291 | [2.479, 4.151] | WIN |
| Stage 8C | MPDD | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | 1.171 | [0.780, 1.577] | WIN |
| Stage 8C | MPDD | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | -0.457 | [-1.169, 0.278] | INCONC |
| Stage 8C | MPDD | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.159 | [-0.278, -0.038] | EQUIV |
| Stage 8C | MPDD | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | 3.451 | [2.008, 5.015] | WIN |
| Stage 8C | MPDD | Small-AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | 0.894 | [0.254, 1.551] | INCONC |
| Stage 8C | MVTec AD 2 / test_public | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | -2.786 | [-3.342, -2.267] | LOSS |
| Stage 8C | MVTec AD 2 / test_public | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.041 | [-0.131, 0.050] | EQUIV |
| Stage 8C | MVTec AD 2 / test_public | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | -2.331 | [-3.005, -1.685] | LOSS |
| Stage 8C | MVTec AD 2 / test_public | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | -0.406 | [-0.738, -0.067] | INCONC |
| Stage 8C | MVTec AD 2 / test_public | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | -3.763 | [-5.030, -2.645] | LOSS |
| Stage 8C | MVTec AD 2 / test_public | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | 0.043 | [-0.176, 0.243] | EQUIV |
| Stage 8C | MVTec AD 2 / test_public | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | -4.120 | [-5.374, -2.935] | LOSS |
| Stage 8C | MVTec AD 2 / test_public | Small-AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | -0.446 | [-0.945, 0.078] | INCONC |
| Stage 8C | MVTec LOCO | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | 0.077 | [-0.510, 0.615] | INCONC |
| Stage 8C | MVTec LOCO | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.114 | [-0.191, -0.038] | EQUIV |
| Stage 8C | MVTec LOCO | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | 2.713 | [1.574, 3.775] | WIN |
| Stage 8C | MVTec LOCO | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | 0.810 | [0.459, 1.148] | INCONC |
| Stage 8C | MVTec LOCO | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | -1.268 | [-2.249, -0.365] | INCONC |
| Stage 8C | MVTec LOCO | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.085 | [-0.269, 0.099] | EQUIV |
| Stage 8C | MVTec LOCO | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | 1.556 | [-0.216, 3.232] | INCONC |
| Stage 8C | MVTec LOCO | Small-AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | 0.219 | [-0.562, 1.019] | INCONC |
| Stage 8C | MVTec LOCO / logical | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | 0.411 | [-0.221, 1.034] | INCONC |
| Stage 8C | MVTec LOCO / logical | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.101 | [-0.202, -0.004] | EQUIV |
| Stage 8C | MVTec LOCO / logical | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | 2.969 | [1.649, 4.255] | WIN |
| Stage 8C | MVTec LOCO / logical | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | 1.055 | [0.646, 1.476] | WIN |
| Stage 8C | MVTec LOCO / logical | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | -1.161 | [-2.446, 0.074] | INCONC |
| Stage 8C | MVTec LOCO / logical | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | 0.103 | [-0.176, 0.382] | EQUIV |
| Stage 8C | MVTec LOCO / logical | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | -0.082 | [-2.401, 2.128] | INCONC |
| Stage 8C | MVTec LOCO / logical | Small-AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | 0.290 | [-0.617, 1.176] | INCONC |
| Stage 8C | MVTec LOCO / structural | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | -0.095 | [-0.473, 0.279] | EQUIV |
| Stage 8C | MVTec LOCO / structural | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.245 | [-0.341, -0.153] | EQUIV |
| Stage 8C | MVTec LOCO / structural | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | 3.851 | [2.940, 4.828] | WIN |
| Stage 8C | MVTec LOCO / structural | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | 0.819 | [0.407, 1.239] | INCONC |
| Stage 8C | MVTec LOCO / structural | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP16 @ full rank | -0.525 | [-1.616, 0.549] | INCONC |
| Stage 8C | MVTec LOCO / structural | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.429 | [-0.734, -0.158] | INCONC |
| Stage 8C | MVTec LOCO / structural | Small-AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | 4.546 | [1.981, 7.621] | WIN |
| Stage 8C | MVTec LOCO / structural | Small-AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | 1.053 | [-0.247, 2.490] | INCONC |

- Paired image-cluster bootstrap, 10,000 resamples. Verdict with a +/-0.50 pp margin: WIN = CI above +0.50, LOSS = CI below -0.50, EQUIV = CI inside [-0.50, +0.50], INCONC otherwise.
- Pre-registered KolektorSDD2 confirmatory rows (K=3) use the Bonferroni (k = 3) interval with a superiority rule (WIN = CI above 0); secondary KolektorSDD2 rows use the 95% bootstrap interval and the +/-0.50 pp margin.
- Stage 4 sets were locked before evaluation (blind); KolektorSDD2 was pre-registered.
