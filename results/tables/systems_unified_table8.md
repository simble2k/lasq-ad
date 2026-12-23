# Unified single-run T4 GPU & CPU-4T systems benchmark and isolated 1,000-SKU scaling

Unified single-run systems benchmark on one Tesla T4 GPU (batch 1) and 4-thread x86_64 CPU (PyTorch 2.11.0+cu130, Python 3.13.16, elapsed 5.7 min) eliminating cross-run mixing and blank cells across DINOv2-B/14, DINOv2-S/14, and DINOv2-G/14, plus isolated child-subprocess 1,000-SKU host RSS measurement and end-to-end CPU-4T encode from covariance.

Source: `data/efficiency/systems_unified_table8.json`; runner: `experiments/benchmark_table8_unified_systems.py`.

## 1. Unified Tesla T4 GPU & CPU-4T latency, decoded RAM, and peak VRAM (zero blanks)

| Method | Backbone | File (KiB) | Dec. (KiB) | T4 Sw (ms) | T4 Backb (ms) | T4 Score (ms) | T4 Total (ms) | Peak VRAM (MiB) | CPU-4T Sw (ms) | CPU-4T Score (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★, 64 KiB (with QR) | DINOv2-B/14 | 64.0 | 486.0 | 4.36 | 53.61 | 1.25 | 54.86 | 232.0 | 8.54 | 6.49 |
| Comp-LDCT-GPTQ4-noQR, 64 KiB (no QR) | DINOv2-B/14 | 64.0 | 486.0 | 1.72 | 53.99 | 1.24 | 55.22 | 232.0 | 10.29 | 7.01 |
| Comp-INT8, 256 KiB | DINOv2-B/14 | 254.8 | 1,008.0 | 3.07 | 54.28 | 1.23 | 55.52 | 232.5 | 15.34 | 10.19 |
| PCA-FP16 (uncompressed) | DINOv2-B/14 | 1,563.5 | 3,126.0 | 7.73 | 54.76 | 2.32 | 57.10 | 234.2 | 39.96 | 33.24 |
| RP-PCA-Tight-FP16, 64 KiB | DINOv2-B/14 | 63.6 | 1,842.2 | 56.02 | 54.86 | 1.43 | 56.31 | 233.3 | 44.70 | 12.95 |
| Comp-LDCT-GPTQ4 ★, full comp. (DINOv2-S) | DINOv2-S/14 | 36.2 | 273.0 | 3.60 | 24.57 | 1.20 | 25.78 | 88.8 | 3.55 | 5.78 |
| SubspaceAD-G, FP32 (DINOv2-G) | DINOv2-G/14 | 5,862.2 | 5,862.0 | 1.89 | 262.80 | 4.40 | 267.20 | 1,760.4 | 0.56 | 61.76 |
| SubspaceAD-G + Comp-LDCT-GPTQ4 ★, 256 KiB | DINOv2-G/14 | 255.3 | 2,016.0 | 9.05 | 268.75 | 1.46 | 270.25 | 1,756.2 | 98.85 | 15.94 |
| SubspaceAD-G + Comp-LDCT-GPTQ4 ★, 64 KiB | DINOv2-G/14 | 63.6 | 486.0 | 3.74 | 275.12 | 1.16 | 276.31 | 1,754.7 | 13.16 | 5.60 |

- All 9 configurations ran consecutively on the same Tesla T4 and x86_64 CPU with verified 0.0 MiB baseline GPU memory before each backbone block (`vitg_shared_mib = 1,573.14 MiB`, `vitg_fp32_roundtrip_max_err = 0.0`).
- On T4, Comp-LDCT-GPTQ4 ★ (64 KiB, with QR) runs in 54.86 ms (4.36 ms switch, 1.25 ms score; 1.72 ms switch without QR), DINOv2-S in 25.78 ms (2.1x faster), and DINOv2-G in 267.20-276.31 ms (4.9-5.0x slower than DINOv2-B). RP-PCA-Tight-FP16 switches in 56.02 ms on T4 (12.8x slower than Comp-LDCT-GPTQ4 ★ with QR) and uses 1,842.2 KiB decoded RAM (3.8x larger).

## 2. Standalone CPU FP32 backbone forward latency (blocks 5-8 mean, 392+784 px)

| Backbone | Threads | p50 (ms) | p95 (ms) | IQR (ms) |
| :--- | ---: | ---: | ---: | ---: |
| DINOv2-B/14 (FP32, 392+784 px) | 4 | 3,959.0 | 4,156.7 | 82.8 |
| DINOv2-B/14 (FP32, 392+784 px) | 1 | 7,406.3 | 7,471.5 | 34.0 |
| DINOv2-S/14 (FP32, 392+784 px) | 4 | 1,487.3 | 1,531.0 | 10.1 |
| DINOv2-S/14 (FP32, 392+784 px) | 1 | 2,921.0 | 2,989.7 | 46.8 |

- Standalone FP32 CPU backbone forwards take 3,959.0 ms (4T) / 7,406.3 ms (1T) for DINOv2-B/14 and 1,487.3 ms (4T) / 2,921.0 ms (1T) for DINOv2-S/14; kept separate from the codec scoring column above.

## 3. 1,000-SKU catalog storage, isolated-subprocess OS VmRSS Delta & rapid 200-class switching

| Method | File (KiB) | Ser. (MiB) | RSS Before (MiB) | RSS Delta (MiB) | RSS/Ser | CPU-4T sw/s | T4 sw/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★, 64 KiB (with QR) | 64.0 | 62.47 | 39.9 | +62.71 | 1.00x | 62.4 | 225.2 |
| Comp-INT8, 256 KiB | 254.8 | 248.83 | 40.1 | +249.57 | 1.00x | 36.7 | 197.8 |
| RP-PCA-Tight-FP16, 64 KiB | 63.6 | 62.07 | 40.1 | +62.31 | 1.00x | 16.5 | 19.8 |
| PCA-FP16 (uncompressed) | 1,563.5 | 1,526.89 | 41.4 | +1,531.50 | 1.00x | 13.2 | 94.3 |

- Each 1,000-SKU catalog is allocated inside a fresh torch-free Python child subprocess (`rss_before ~ 40 MiB`), eliminating the glibc freed-arena artifact: OS VmRSS Delta tracks serialized storage at 1.00x across all four codecs (+62.71 MiB for Comp-LDCT-GPTQ4 ★ vs. +1,531.50 MiB for PCA-FP16, 24.4x smaller).
- Rapid 200-class switching reaches 62.4 sw/s on CPU-4T (4.7x PCA-FP16, 3.8x RP-PCA-Tight-FP16) and 225.2 sw/s on Tesla T4 (2.4x PCA-FP16, 11.4x RP-PCA-Tight-FP16).

## 4. End-to-end CPU-4T offline encode from covariance (2-scale float64 eigendecomp + codec)

| Method | File (KiB) | Full from cov p50 (ms) | Full p95 (ms) | Codec-only p50 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★, 64 KiB (with QR) | 64.0 | 466.33 | 478.23 | 374.32 |
| Comp-INT8, 256 KiB | 254.8 | 134.26 | 134.94 | 12.14 |
| RP-PCA-Tight-FP16, 64 KiB | 63.6 | 1,913.63 | 2,021.88 | joint RP+eigh |
| PCA-FP16 (uncompressed) | 1,563.5 | 189.90 | 194.68 | 74.98 |

- Shared 2-scale float64 eigendecomposition takes 121.63 ms on CPU-4T; pure `quantize_int4_columns` GPTQ4 takes 347.97 ms (within 5.1% of the 366.5 ms Tier 5 CPU benchmark). End-to-end from covariance, Comp-LDCT-GPTQ4 ★ encodes in 466.33 ms vs. 1,913.63 ms for RP-PCA-Tight-FP16 (4.1x faster).
