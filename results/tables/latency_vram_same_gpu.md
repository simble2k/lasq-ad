# Single-device end-to-end latency and peak VRAM comparison (Tesla T4)

| Method | Shared MiB | Per-class KiB | Switch p50 (ms) | Backbone p50 (ms) | Scoring p50 (ms) | Total p50 (ms) | FPS | Peak VRAM (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB (DINOv2-B, 392+784) | 124.6 | 64.0 | 4.34 | 60.42 | 1.31 | 61.79 | 16.2 | 225.2 |
| Comp-INT8 @ 256 KiB (DINOv2-B, 392+784) | 124.6 | 254.8 | 3.19 | 62.07 | 1.29 | 63.41 | 15.8 | 225.5 |
| PCA-FP16 full (DINOv2-B, 392+784) | 124.6 | 1,659.5 | 8.28 | 64.70 | 2.89 | 67.57 | 14.8 | 228.1 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB (DINOv2-S, 392+784) | 31.9 | 37.0 | 2.64 | 28.71 | 1.25 | 29.96 | 33.4 | 85.0 |
| SubspaceAD-G FP32 (DINOv2-G, 672) | 1573.1 | 5,298.0 | 1.18 | 352.80 | 5.17 | 358.21 | 2.8 | 1746.0 |
| SubspaceAD-G + Comp-LDCT-GPTQ4 ★ @ 256 KiB | 1573.1 | 255.3 | 4.53 | 310.08 | 1.61 | 311.73 | 3.2 | 1742.7 |
| SubspaceAD-G + Comp-LDCT-GPTQ4 ★ full | 1573.1 | 495.2 | 7.93 | 340.76 | 2.69 | 343.43 | 2.9 | 1744.0 |
| PatchCore WRN50 1% (224) | 262.8 | 14,865.9 | 3.06 | 15.28 | 2.36 | 17.65 | 56.6 | 341.1 |
| STFPM-MobileNetV2 (256) | 2.1 | 2,119.2 | 8.43 | 7.93 | 0.69 | 8.62 | 116.0 | 29.7 |

- Measured on one fixed Tesla T4 GPU (batch = 1, 100 timed images after 10 warmup images on synthetic RGB inputs, 25 cold reloads for class-switch latency; metadata in `data/efficiency/latency_vram_metadata.json`).
- DINOv2-B Comp-LDCT-GPTQ4 ★ @ 64 KiB runs at 61.79 ms/image (16.2 FPS, 225.2 MiB peak VRAM), faster in both switching (4.34 vs 8.28 ms) and scoring (1.31 vs 2.89 ms) than uncompressed PCA-FP16 (67.57 ms, 14.8 FPS).
- DINOv2-S Comp-LDCT-GPTQ4 ★ @ 64 KiB reaches 29.96 ms/image (33.4 FPS) at 85.0 MiB peak VRAM; compressing SubspaceAD-G to 256 KiB trims per-class storage 20.8× (5,298.0 → 255.3 KiB) and scoring time 3.2× (5.17 → 1.61 ms).
