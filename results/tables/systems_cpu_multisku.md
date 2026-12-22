# CPU latency, 1,000-SKU catalog scaling, and offline CPU encode cost (DINOv2-B/14 & DINOv2-S/14)

CPU (x86_64, 1-thread and 4-thread) and 1,000-SKU catalog systems benchmark (PyTorch 2.11.0+cu130, Python 3.13.16, Tesla T4 GPU for GPU switching comparison; 4.53 min total) profiling: (A) CPU codec switch/scoring and DINOv2-B/S forward latency, (B) 1,000 distinct serialized per-class payloads resident in host RAM and rapid 200-class switching on CPU-4T and GPU, and (C) pure offline quantizer encoding cost on CPU-4T.

Source: `data/efficiency/systems_cpu_multisku.json`; runner: `experiments/benchmark_cpu_multisku_systems.py`.

## 1. Part A1: CPU codec class-switch and scoring latency (D = 768, 2 scales, out = 256x256)

| Threads | Method | File (KiB) | Decoded RAM (KiB) | Switch p50 / p95 (ms) | Scoring p50 / p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | Comp-LDCT-GPTQ4 ★, 64 KiB (with QR) | 64.0 | 486.0 | 9.99 / 10.25 | 11.83 / 12.92 |
| 1 | Comp-LDCT-GPTQ4-noQR, 64 KiB (no QR) | 64.0 | 486.0 | 7.46 / 8.15 | 10.36 / 10.91 |
| 1 | Comp-INT8, 256 KiB | 254.8 | 1,008.0 | 7.89 / 8.27 | 17.85 / 18.45 |
| 1 | PCA-FP16 (uncompressed) | 1,563.5 | 3,126.0 | 34.02 / 45.68 | 68.61 / 71.20 |
| 1 | RP-PCA-Tight-FP16, 64 KiB | 63.6 | 1,842.2 | 39.23 / 39.98 | 24.71 / 25.87 |
| 4 | Comp-LDCT-GPTQ4 ★, 64 KiB (with QR) | 64.0 | 486.0 | 9.59 / 11.33 | 7.55 / 7.83 |
| 4 | Comp-LDCT-GPTQ4-noQR, 64 KiB (no QR) | 64.0 | 486.0 | 4.99 / 5.78 | 7.77 / 8.09 |
| 4 | Comp-INT8, 256 KiB | 254.8 | 1,008.0 | 18.61 / 19.03 | 12.04 / 12.65 |
| 4 | PCA-FP16 (uncompressed) | 1,563.5 | 3,126.0 | 46.18 / 48.11 | 36.94 / 38.11 |
| 4 | RP-PCA-Tight-FP16, 64 KiB | 63.6 | 1,842.2 | 48.66 / 50.53 | 14.62 / 15.31 |

- On 4 CPU threads, Comp-LDCT-GPTQ4 ★ switches in 9.59 ms (4.8x faster than PCA-FP16 at 46.18 ms and 5.1x faster than RP-PCA-Tight-FP16 at 48.66 ms) and scores in 7.55 ms (4.9x faster than PCA-FP16 at 36.94 ms).

## 2. Part A2: DINOv2 CPU forward latency (FP32, blocks 5-8 mean, 392+784 px)

| Backbone | Threads | p50 (ms) | p95 (ms) | IQR (ms) |
| :--- | ---: | ---: | ---: | ---: |
| DINOv2-B/14 (FP32, 392+784 px) | 1 | 9,390.5 | 9,397.0 | 83.3 |
| DINOv2-B/14 (FP32, 392+784 px) | 4 | 4,633.0 | 4,728.9 | 37.0 |
| DINOv2-S/14 (FP32, 392+784 px) | 1 | 3,252.4 | 3,293.1 | 67.4 |
| DINOv2-S/14 (FP32, 392+784 px) | 4 | 1,673.9 | 1,700.5 | 18.6 |

- On unaccelerated x86_64 CPU (4 threads), DINOv2-B/14 takes 4,633.0 ms and DINOv2-S/14 takes 1,673.9 ms (2.8x faster), confirming that the frozen backbone dominates CPU inference time.

## 3. Part B: 1,000-SKU resident catalog footprint & rapid 200-class switching

| Method | Single (KiB) | Total Serialized (MiB) | Host RSS Delta (MiB)* | CPU-4T 200 switches | GPU T4 200 switches |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★, 64 KiB (with QR) | 64.0 | 62.47 | 0.00 | 3.695 (54.1 sw/s) | 0.917 (218.0 sw/s) |
| Comp-INT8, 256 KiB | 254.8 | 248.83 | 191.13 | 6.149 (32.5 sw/s) | 1.038 (192.7 sw/s) |
| RP-PCA-Tight-FP16, 64 KiB | 63.6 | 62.07 | 0.00 | 13.134 (15.2 sw/s) | 10.942 (18.3 sw/s) |
| PCA-FP16 (uncompressed) | 1,563.5 | 1,526.89 | 1,279.41 | 16.929 (11.8 sw/s) | 2.097 (95.4 sw/s) |

- Total serialized storage across 1,000 distinct SKUs is 62.47 MiB for Comp-LDCT-GPTQ4 ★ vs. 1,526.89 MiB for PCA-FP16 (24.4x smaller). Rapid switching reaches 54.1 sw/s on CPU-4T (3.6x RP-PCA-Tight-FP16, 4.6x PCA-FP16) and 218.0 sw/s on Tesla T4 (11.9x RP-PCA-Tight-FP16, 2.3x PCA-FP16).
- *Allocator caveat: because Part A2 loaded DINOv2 on CPU before Part B, the glibc/PyTorch heap already retained freed arena pages above 62.5 MiB (rss_before = 1,470.65 MiB), so 1,000 64 KiB allocations reused existing heap pages (0.00 MiB incremental OS RSS) whereas Comp-INT8 (+191.13 MiB) and PCA-FP16 (+1,279.41 MiB) forced additional OS RSS growth. Use Total Serialized (MiB) as the true resident payload footprint.

## 4. Part C: Pure offline quantizer encode cost (CPU 4-thread, 2 scales, D = 768)

| Budget | Method | Encode p50 (ms) | IQR (ms) | Obj tr(d^T H_g d) | Energy Ratio | sin(theta_max) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 KiB (80/80 cols) | Comp-LDCT-RTN4 peak | 10.16 | 0.25 | 0.1581 | 1.8764x | 0.1934 |
| 64 KiB (80/80 cols) | Comp-LDCT-Clip4 MSE-clip | 17.39 | 0.16 | 0.1010 | 1.5792x | 0.1471 |
| 64 KiB (80/80 cols) | Comp-LDCT-RTN4 group-64 (+22 B/col) | 10.76 | 0.07 | 0.0946 | 1.5246x | 0.1368 |
| 64 KiB (80/80 cols) | Comp-LDCT-GPTQ4 ★ (1-pass) | 366.46 | 10.08 | 0.0220 | 1.0812x | 0.2347 |
| 64 KiB (80/80 cols) | Comp-LDCT-CD4 (GPTQ + 10-pass CD) | 1,228.89 | 22.67 | 0.0214 | 1.0781x | 0.2363 |
| 64 KiB (80/80 cols) | Comp-LDCT-CD4 (RTN + 10-pass CD) | 1,303.01 | 35.25 | 0.0367 | 1.1522x | 0.3517 |
| 64 KiB (80/80 cols) | RP-PCA-Tight-FP16 | 2,070.86 | 25.96 | — | — | — |
| 16 KiB (16/16 cols) | Comp-LDCT-RTN4 peak | 6.69 | 0.06 | 0.0338 | 2.1233x | 0.1770 |
| 16 KiB (16/16 cols) | Comp-LDCT-Clip4 MSE-clip | 11.17 | 0.30 | 0.0241 | 1.8453x | 0.1380 |
| 16 KiB (16/16 cols) | Comp-LDCT-RTN4 group-64 (+22 B/col) | 8.03 | 0.21 | 0.0182 | 1.6000x | 0.1225 |
| 16 KiB (16/16 cols) | Comp-LDCT-GPTQ4 ★ (1-pass) | 296.21 | 5.67 | 0.0045 | 1.1042x | 0.2137 |
| 16 KiB (16/16 cols) | Comp-LDCT-CD4 (GPTQ + 10-pass CD) | 978.24 | 12.58 | 0.0044 | 1.1002x | 0.2191 |
| 16 KiB (16/16 cols) | Comp-LDCT-CD4 (RTN + 10-pass CD) | 822.10 | 4.71 | 0.0075 | 1.1915x | 0.2528 |
| 16 KiB (16/16 cols) | RP-PCA-Tight-FP16 | 1,237.89 | 62.95 | — | — | — |

- At 64 KiB on CPU-4T, 1-pass GPTQ4 takes 366.46 ms (3.4x faster than GPTQ4 + 10-pass CD at 1,228.89 ms and 5.6x faster than RP-PCA-Tight-FP16 at 2,070.86 ms) while staying within 2.37% of the 10-pass CD objective.
