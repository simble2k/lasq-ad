# Statistical contrasts on Dev-27 (development set)

| Run | Data | Metric | A | B | A - B (pp) | CI | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Coreset-INT8-1NN @ 64 KiB | 22.650 | [21.669, 23.628] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Coreset-PQ16-1NN @ 64 KiB | 17.094 | [16.225, 17.957] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-FP16 @ 64 KiB | 2.487 | [2.108, 2.864] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4 ★ [784 only] @ 64 KiB | -0.412 | [-0.692, -0.130] | INCONC |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-LDCT-RTN4 @ 64 KiB | 2.230 | [1.819, 2.647] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-LDCT-Clip4 @ 64 KiB | 2.188 | [1.771, 2.607] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-LDCT-GPTQ4 @ 64 KiB | 2.445 | [2.018, 2.877] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | PCA-FP32 @ 64 KiB | 2.051 | [1.641, 2.466] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-GPTQ4-EigW @ 64 KiB | -0.080 | [-0.162, 0.011] | EQUIV |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | MeanOnly @ fixed | 46.437 | [45.282, 47.629] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | DiagGauss-LW @ fixed | 51.816 | [50.644, 52.992] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Mahalanobis-LW @ fixed | -0.261 | [-0.550, 0.015] | INCONC |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | Mahalanobis-LW @ fixed | 0.429 | [0.282, 0.578] | INCONC |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | Coreset-INT8-1NN @ 256 KiB | 9.678 | [8.888, 10.456] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | Coreset-PQ64-1NN @ 256 KiB | 3.407 | [2.863, 3.960] | WIN |
| Stage 8 (Table 8) | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-FP16 @ 256 KiB | 0.818 | [0.621, 1.020] | WIN |
| Stage 8 mechanism | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-RTN4 @ 64 KiB | 0.600 | [0.438, 0.758] | INCONC |
| Stage 8 mechanism | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ (Hessian off-diagonal x0.5) @ 64 KiB | Comp-LDCT-RTN4 @ 64 KiB | 0.538 | [0.404, 0.676] | INCONC |
| Stage 8 mechanism | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-Clip4 (diag(H)-weighted clip) @ 64 KiB | 0.192 | [0.068, 0.322] | EQUIV |
| Stage 8 mechanism | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ (MSE-clip scales + GPTQ) @ 64 KiB | Comp-LDCT-GPTQ4 ★ @ 64 KiB | 0.041 | [-0.044, 0.122] | EQUIV |
| Stage 8 mechanism | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-GPTQ4 @ 64 KiB | Comp-LDCT-GPTQ4 ★ @ 64 KiB | 0.101 | [0.012, 0.188] | EQUIV |
| Stage 8C | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | RP-PCA-Tight-FP16 @ 64 KiB | 0.768 | [0.447, 1.093] | INCONC |
| Stage 8C | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 128 KiB | RP-PCA-Tight-FP16 @ 128 KiB | 0.316 | [0.131, 0.502] | INCONC |
| Stage 8C | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | RP-PCA-Tight-FP16 @ 256 KiB | 0.176 | [0.032, 0.314] | EQUIV |
| Stage 8C | Dev-27 (MVTec AD + VisA) | AUPRO@5 | RP-PCA-Tight-FP16 @ 64 KiB | RP-PCA-FP16 @ 64 KiB | 1.721 | [1.371, 2.077] | WIN |
| Stage 8C | Dev-27 (MVTec AD + VisA) | AUPRO@5 | RP-PCA-Tight-FP16 @ 128 KiB | RP-PCA-FP16 @ 128 KiB | 1.511 | [1.212, 1.815] | WIN |
| Stage 8C | Dev-27 (MVTec AD + VisA) | AUPRO@5 | RP-PCA-Tight-FP16 @ 256 KiB | RP-PCA-FP16 @ 256 KiB | 0.643 | [0.442, 0.841] | INCONC |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-INT8 @ full rank | -0.001 | [-0.009, 0.007] | EQUIV |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | -0.004 | [-0.009, 0.001] | EQUIV |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -0.413 | [-0.501, -0.328] | INCONC |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-RTN4 @ full rank | 0.931 | [0.714, 1.151] | WIN |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-INT8 ★ @ full rank | -0.409 | [-0.496, -0.324] | EQUIV |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ 256 KiB | PCA-INT8 @ 256 KiB | 0.836 | [0.611, 1.062] | WIN |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ 128 KiB | PCA-INT8 @ 128 KiB | 2.014 | [1.592, 2.437] | WIN |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ 64 KiB | PCA-INT8 @ 64 KiB | 3.889 | [3.211, 4.564] | WIN |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ 512 KiB | PCA-INT8 @ 512 KiB | 0.248 | [0.117, 0.382] | EQUIV |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | PCA-INT8 @ 128 KiB | 2.212 | [1.891, 2.531] | WIN |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ 128 KiB | Comp-RTN4 @ 128 KiB | 1.391 | [1.125, 1.664] | WIN |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ 256 KiB | PCA-INT8 @ 256 KiB | 0.558 | [0.361, 0.751] | INCONC |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-INT8 ★ @ 64 KiB | 1.063 | [0.690, 1.443] | WIN |
| Stage 1 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 5.434 | [4.900, 5.978] | WIN |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-Clip4 @ 64 KiB | Comp-DCT2D-RTN4 @ 64 KiB | 0.216 | [0.048, 0.382] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-DCT2D-RTN4 @ 64 KiB | 0.488 | [0.321, 0.652] | INCONC |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-Clip4 @ full rank | Comp-DCT2D-RTN4 @ full rank | 0.191 | [0.117, 0.266] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | Comp-DCT2D-RTN4 @ full rank | 0.325 | [0.242, 0.409] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-Clip4 @ full rank | Comp-LDCT-RTN4 @ full rank | 0.165 | [0.079, 0.251] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | Comp-LDCT-RTN4 @ full rank | 0.300 | [0.225, 0.377] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | Comp-LDCT-Clip4 @ full rank | 0.135 | [0.071, 0.199] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-RTN4 @ full rank | Comp-DCT2D-RTN4 @ full rank | 0.025 | [-0.066, 0.115] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8-noQR @ full rank | Comp-INT8 ★ @ full rank | -0.001 | [-0.002, 0.000] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-Clip4 @ 128 KiB | Comp-DCT2D-RTN4 @ 128 KiB | 0.097 | [0.004, 0.186] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 128 KiB | Comp-DCT2D-RTN4 @ 128 KiB | 0.282 | [0.193, 0.371] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-Clip4 @ 128 KiB | Comp-LDCT-RTN4 @ 128 KiB | 0.134 | [0.025, 0.244] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 128 KiB | Comp-LDCT-RTN4 @ 128 KiB | 0.320 | [0.226, 0.417] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 128 KiB | Comp-LDCT-Clip4 @ 128 KiB | 0.186 | [0.110, 0.264] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-RTN4 @ 128 KiB | Comp-DCT2D-RTN4 @ 128 KiB | -0.037 | [-0.149, 0.076] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8-noQR @ 128 KiB | Comp-INT8 ★ @ 128 KiB | 0.000 | [-0.001, 0.002] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-Clip4 @ 64 KiB | Comp-LDCT-RTN4 @ 64 KiB | 0.283 | [0.098, 0.473] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-RTN4 @ 64 KiB | 0.555 | [0.371, 0.744] | INCONC |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ 64 KiB | Comp-LDCT-Clip4 @ 64 KiB | 0.272 | [0.155, 0.394] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-RTN4 @ 64 KiB | Comp-DCT2D-RTN4 @ 64 KiB | -0.067 | [-0.286, 0.147] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8-noQR @ 64 KiB | Comp-INT8 ★ @ 64 KiB | -0.001 | [-0.003, 0.001] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | -0.412 | [-0.499, -0.328] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-RTN4 @ full rank | PCA-FP16 @ full rank | -0.387 | [-0.468, -0.307] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-Clip4 @ full rank | PCA-FP16 @ full rank | -0.222 | [-0.289, -0.157] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-GPTQ4 ★ @ full rank | PCA-FP16 @ full rank | -0.087 | [-0.119, -0.056] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | -0.004 | [-0.009, 0.001] | EQUIV |
| Stage 7 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-INT8-noQR @ full rank | PCA-FP16 @ full rank | -0.005 | [-0.010, 0.000] | EQUIV |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-LDCT-RTN4 @ 64 KiB | 0.068 | [-0.153, 0.294] | EQUIV |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-LDCT-RTN4 @ full rank | -0.026 | [-0.117, 0.066] | EQUIV |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 5.366 | [4.840, 5.888] | WIN |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-RDCT-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 2.573 | [2.084, 3.070] | WIN |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 5.434 | [4.900, 5.978] | WIN |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-Haar-RTN4 @ 64 KiB | 0.009 | [-0.180, 0.200] | EQUIV |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-LDCT-RTN4 @ 64 KiB | Comp-Haar-RTN4 @ 64 KiB | -0.059 | [-0.257, 0.137] | EQUIV |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-RTN4 @ full rank | 0.931 | [0.714, 1.151] | WIN |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 @ full rank | Comp-Haar-RTN4 @ full rank | -0.024 | [-0.117, 0.070] | EQUIV |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 (spectral-optimal split, contiguous) @ 64 KiB | Comp-DCT2D-RTN4 (equal 50/50 split, contiguous) @ 64 KiB | 0.411 | [0.072, 0.745] | INCONC |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 (equal 50/50 split, strided) @ 64 KiB | Comp-DCT2D-RTN4 (equal 50/50 split, contiguous) @ 64 KiB | 0.555 | [0.280, 0.825] | INCONC |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 (spectral-optimal split, contiguous) @ 128 KiB | Comp-DCT2D-RTN4 (equal 50/50 split, contiguous) @ 128 KiB | 0.014 | [-0.128, 0.156] | EQUIV |
| Stage 6 | Dev-27 (MVTec AD + VisA) | AUPRO@5 | Comp-DCT2D-RTN4 (equal 50/50 split, strided) @ 128 KiB | Comp-DCT2D-RTN4 (equal 50/50 split, contiguous) @ 128 KiB | 0.073 | [-0.066, 0.216] | EQUIV |

- Paired image-cluster bootstrap, 10,000 resamples. Verdict with a +/-0.50 pp margin: WIN = CI above +0.50, LOSS = CI below -0.50, EQUIV = CI inside [-0.50, +0.50], INCONC otherwise.
