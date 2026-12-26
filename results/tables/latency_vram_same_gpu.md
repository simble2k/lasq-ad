# Single-device end-to-end latency and peak VRAM comparison (Tesla T4)

| Method | Shared MiB | Benchmarked bank KiB | Switch p50 (ms) | Backbone p50 (ms) | Scoring p50 (ms) | Total p50 (ms) | FPS | Peak VRAM (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB (DINOv2-B, 392+784) | 124.6 | 64.0 | 4.34 | 60.42 | 1.31 | 61.79 | 16.2 | 225.2 |
| Comp-INT8 @ 256 KiB (DINOv2-B, 392+784) | 124.6 | 254.8 | 3.19 | 62.07 | 1.29 | 63.41 | 15.8 | 225.5 |
| PCA-FP16 full (DINOv2-B, 392+784) | 124.6 | 1,659.5 | 8.28 | 64.70 | 2.89 | 67.57 | 14.8 | 228.1 |
| Comp-LDCT-GPTQ4 ★ full rank, <= 64 KiB cap (DINOv2-S, 392+784) | 31.9 | 37.0 | 2.64 | 28.71 | 1.25 | 29.96 | 33.4 | 85.0 |
| SubspaceAD-G FP32 (DINOv2-G, 672) | 1573.1 | 5,298.0 | 1.18 | 352.80 | 5.17 | 358.21 | 2.8 | 1746.0 |
| SubspaceAD-G + Comp-LDCT-GPTQ4 ★ @ 256 KiB | 1573.1 | 255.3 | 4.53 | 310.08 | 1.61 | 311.73 | 3.2 | 1742.7 |
| SubspaceAD-G + Comp-LDCT-GPTQ4 ★ full | 1573.1 | 495.2 | 7.93 | 340.76 | 2.69 | 343.43 | 2.9 | 1744.0 |
| PatchCore WRN50 1% (224) | 262.8 | 14,865.9 | 3.06 | 15.28 | 2.36 | 17.65 | 56.6 | 341.1 |
| STFPM-MobileNetV2 (256) | 2.1 | 2,119.2 | 8.43 | 7.93 | 0.69 | 8.62 | 116.0 | 29.7 |

- Measured on one fixed Tesla T4 GPU (batch = 1, 100 timed images after 10 warmup images on a single synthetic RGB class `synthetic_rgb`, 25 cold reloads for class-switch latency; metadata in `data/efficiency/latency_vram_metadata.json`).
- Bank sizes in the `Benchmarked bank KiB` column reflect the single synthetic class fitted for timing (e.g., 5,298.0 KiB FP32 and 495.2 KiB full-rank complement for SubspaceAD-G), not dataset-averaged class sizes (Real-IAD 30-class means: 5,857.2 KiB / 425.1 KiB; Dev-27 means: 5,842.2 KiB / 427.0 KiB in `subspacead_g_compression.md`).
- For DINOv2-S/14 (D = 384), the full complement fits in 37.0 KiB — well below the 64 KiB cap (consistent with the 36.76 KiB Dev-27 mean in `benchmark_100pct_results.md`), so the bank is full-rank rather than truncated to 64 KiB.
- Shared and per-class sizes for PatchCore WRN50 (262.8 MiB) and STFPM-MobileNetV2 (2.1 MiB shared, 2,119.2 KiB student) reflect the full FP32 torchvision modules instantiated by the timing harness, whereas `sota_lowmem_comparison.md` reports truncated/FP16 parameter accounting (95.0 MiB for WRN50; 0.9 MiB / 972.0 KiB for STFPM).
- Backbone timing exhibits run-to-run clock/thermal drift on the shared T4 (60.42–64.70 ms for identical DINOv2-B/14 passes; 310.08–352.80 ms for identical DINOv2-G/14 passes), so differences in total p50 latency across rows sharing the same backbone should not be attributed to compression. Only the scoring and class-switch times isolate codec overhead: DINOv2-B scoring drops from 2.89 to 1.31 ms (switch 8.28 -> 4.34 ms), and SubspaceAD-G scoring drops from 5.17 to 1.61 ms at 256 KiB (2.69 ms at full rank).
