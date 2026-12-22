# Unified Tesla T4 latency, decoded VRAM, and offline build cost (DINOv2-B/14)

Controlled single-device Tesla T4 systems benchmark (PyTorch 2.11.0+cu130, Python 3.13.16, DINOv2-B/14 at 392+784 px, synthetic class calibrated to Dev-27 median spectra) profiling (1) unified inference, class-switch latency, and decoded GPU bank memory across all five DINOv2-B codecs—including QR on/off and `RP-PCA-Tight-FP16`—and (2) offline per-class build time and memory.

Source: `data/efficiency/systems_benchmark_t4.json`; runner: `experiments/benchmark_systems_t4.py`. Earlier cross-backbone T4 timings (DINOv2-S and DINOv2-G) remain in [latency_vram_same_gpu.md](latency_vram_same_gpu.md).

## 1. Unified Tesla T4 inference, class switch, and decoded bank VRAM (batch = 1, 60 timed iters, 25 cold reloads)

| Method | File (KiB) | Decoded VRAM (KiB) | Switch p50 (ms) | Backbone p50 (ms) | Scoring p50 (ms) | Total p50 (ms) | Peak GPU (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★, 64 KiB (with QR) | 64.0 | 486.0 | 2.76 | 54.01 | 1.22 | 55.38 | 221.9 |
| Comp-LDCT-GPTQ4-noQR, 64 KiB (no QR) | 64.0 | 486.0 | 1.80 | 54.48 | 1.20 | 55.73 | 221.9 |
| Comp-INT8, 256 KiB | 254.8 | 1,008.0 | 3.03 | 55.36 | 1.23 | 56.64 | 222.5 |
| PCA-FP16 (uncompressed) | 1,563.5 | 3,126.0 | 8.02 | 56.15 | 2.36 | 58.56 | 225.2 |
| RP-PCA-Tight-FP16, 64 KiB | 63.6 | 1,842.2 | 55.25 | 56.63 | 1.45 | 58.15 | 223.3 |

- Load-time QR adds only 0.96 ms per class switch (2.76 vs. 1.80 ms) at zero extra bytes.
- RP-PCA-Tight-FP16 omits its ~968 KiB projection matrix from the serialized file and regenerates it via seeded float64 QR at load time, making class switching 20x slower (55.25 vs. 2.76 ms) and decoded GPU bank memory 3.8x larger (1,842.2 vs. 486.0 KiB) than Comp-LDCT-GPTQ4 ★.

## 2. Offline per-class build cost — Stage A: streaming DINOv2-B extraction + online covariance (batch = 8)

| Class size | Wall time | Py heap peak (MiB) | Host RSS (MiB) | Peak GPU (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| N = 200 images (MVTec-scale) | 15.85 s (79.22 ms/img) | 0.03 | 1,870.3 | 906.8 |
| N = 600 images (VisA-scale) | 49.03 s (81.72 ms/img) | 0.03 | 1,870.3 | 895.4 |
| N = 1,200 images (Real-IAD-scale) | 105.14 s (87.62 ms/img) | 0.03 | 1,870.3 | 896.1 |

- Host RSS remains flat at ~1.87 GiB (1,870.3 MiB) from N = 200 to N = 1,200 images thanks to single-pass online covariance accumulation (`experiments/streaming_pca.py`).

## 3. Offline per-class build cost — Stage B: pure codec encoding (2 scales, D = 768, median over 10 runs)

| Stage / Codec | Median time | IQR (ms) | Py heap peak (MiB) | Peak GPU (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| Eigendecomp. only (FP64, 2 scales) | 122.79 ms | 3.05 | 0.00 | 404.3 |
| Comp-LDCT-GPTQ4 ★ (eigendec. + DCT + GPTQ4) | 870.98 ms | 6.49 | 0.26 | 404.3 |
| Comp-LDCT-GPTQ4 ★ encode only | 750.03 ms | 12.85 | 0.26 | 404.3 |
| Comp-LDCT-RTN4 encode only | 53.60 ms | 1.82 | 0.21 | 404.3 |
| Comp-INT8 encode only | 12.05 ms | 0.51 | 0.86 | 404.3 |
| PCA-FP16 encode only | 69.31 ms | 2.02 | 8.29 | 404.3 |
| RP-PCA-Tight-FP16 (binary search + RP QR) | 2,154.18 ms | 19.73 | 2.21 | 455.5 |

- Full Comp-LDCT-GPTQ4 ★ encoding (eigendecomp + DCT + GPTQ4) takes 870.98 ms (< 6% of N = 200 build time and < 0.9% of N = 1,200 build time), 2.5x faster than RP-PCA-Tight-FP16 (2,154.18 ms).
