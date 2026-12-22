# Compressing SubspaceAD-G (DINOv2-G/14, 672 px) across Real-IAD, MVTec AD and VisA

Plugin compression study applying our complement + left-DCT + GPTQ 4-bit codec (`Comp-LDCT-GPTQ4 ★`) directly to the strongest baseline detector in the SOTA comparison (`SubspaceAD-G`: frozen DINOv2-G/14, 672 px, blocks 22-28, D = 1,536, 5.86 MiB/class in FP32) across all 57 classes (Real-IAD 30/30, MVTec AD 15/15, VisA 12/12).

Every arm shares the exact same DINOv2-G/14 forward pass and 256×256 full-frame scoring; per-class files live in `data/subspacead_g/`.

## 1. Real-IAD (30/30 classes): Compressing SubspaceAD-G

| Method | Raw KiB | Comp. vs FP32 | Cols | AUPRO@5 | Δ vs FP32 (pp) | AUPRO@30 | Pixel AP | Pixel AUROC | I-AUROC | Load ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SubspaceAD-G (FP32 ref) | 5,857.2 | 1.0× | 975 | 91.41 | +0.00 | 97.73 | 46.70 | 99.26 | 90.22 | 0.00 |
| PCA-FP16 @ full rank | 2,928.9 | 2.0× | 975 | 91.41 | +0.00 | 97.73 | 46.70 | 99.26 | 90.22 | 25.51 |
| Comp-FP16 @ full rank | 1,685.7 | 3.5× | 561 | 91.41 | +0.00 | 97.73 | 46.70 | 99.26 | 90.22 | 7.41 |
| Comp-LDCT-GPTQ4 ★ @ full rank | 425.1 | 13.8× | 561 | 91.38 | -0.03 | 97.71 | 46.74 | 99.24 | 90.14 | 11.30 |
| Comp-LDCT-GPTQ4 ★ @ 512 KiB | 425.1 | 13.8× | 561 | 91.38 | -0.03 | 97.71 | 46.74 | 99.24 | 90.14 | 10.90 |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB | 255.3 | 22.9× | 335 | 91.27 | -0.14 | 97.69 | 45.03 | 99.24 | 90.13 | 5.75 |
| Comp-LDCT-GPTQ4 ★ @ 128 KiB | 127.5 | 45.9× | 165 | 90.91 | -0.50 | 97.58 | 43.03 | 99.22 | 89.87 | 5.39 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | 63.6 | 92.2× | 80 | 90.15 | -1.26 | 97.34 | 40.82 | 99.15 | 89.20 | 15.80 |
| Comp-INT8 @ 256 KiB | 255.7 | 22.9× | 168 | 90.98 | -0.43 | 97.62 | 42.83 | 99.24 | 89.98 | 2.41 |
| Comp-LDCT-RTN4 @ 256 KiB | 255.3 | 22.9× | 335 | 91.21 | -0.20 | 97.57 | 45.02 | 99.16 | 90.19 | 4.90 |
| PCA-LDCT-GPTQ4 @ 256 KiB | 255.3 | 22.9× | 335 | 90.57 | -0.84 | 97.36 | 46.70 | 99.05 | 88.59 | 5.39 |
| Comp-Oracle-FP32 @ 256 KiB | 2,016.0 | 2.9× | 335 | 91.30 | -0.11 | 97.71 | 44.92 | 99.26 | 90.22 | 0.00 |

- Uncompressed parity check on all 30 Real-IAD classes: `SubspaceAD-G (FP32 ref)` = 91.41 AUPRO@5 vs 91.38 in `sota_lowmem_comparison.md` (Δ = +0.03 pp; max per-class |Δ| = 0.28 pp). `Comp. vs FP32` is the total-storage ratio mean(FP32 KiB) / mean(Raw KiB).
- At full complement rank (425.1 KiB, 13.8× smaller total bank storage than FP32), Comp-LDCT-GPTQ4 ★ reaches 91.38 AUPRO@5 (-0.03 pp, EQUIV). At 256 KiB (22.9× smaller), it reaches 91.27 (-0.14 pp, EQUIV within ±0.50 pp and EQUIV to the same-column FP32 Oracle at 91.30). Even at 64 KiB (92.2× smaller), its mean AUPRO@5 (90.15) exceeds every non-giant method on Real-IAD.
- Note: `Load ms` for the first quantized arm (64 KiB, 15.80 ms) includes one-time CUDA/QR kernel warmup; controlled cold-reload switching latencies are reported in `latency_vram_same_gpu.md`.

## 2. Real-IAD (30/30 classes): Statistical contrasts (AUPRO@5, class-level bootstrap + Wilcoxon + Holm)

| Contrast | Δ (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict (±0.50 pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ @ full rank vs SubspaceAD-G (FP32 ref) | -0.03 | [-0.06, +0.00] | 10/30 | 0.4888 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 512 KiB vs SubspaceAD-G (FP32 ref) | -0.03 | [-0.06, +0.00] | 9/30 | 0.3761 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB vs SubspaceAD-G (FP32 ref) | -0.14 | [-0.19, -0.08] | 5/30 | 0.0009 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 128 KiB vs SubspaceAD-G (FP32 ref) | -0.50 | [-0.63, -0.37] | 2/30 | < 0.0001 | LOSS |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB vs SubspaceAD-G (FP32 ref) | -1.26 | [-1.52, -1.02] | 0/30 | < 0.0001 | LOSS |
| Comp-LDCT-GPTQ4 ★ @ full rank vs PCA-FP16 @ full rank | -0.03 | [-0.06, +0.00] | 10/30 | 0.4888 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB vs PCA-LDCT-GPTQ4 @ 256 KiB | +0.71 | [+0.14, +1.32] | 16/30 | 0.6162 | INCONC |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB vs Comp-LDCT-RTN4 @ 256 KiB | +0.06 | [-0.16, +0.28] | 14/30 | 0.7861 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB vs Comp-Oracle-FP32 @ 256 KiB | -0.03 | [-0.07, +0.01] | 14/30 | 0.7861 | EQUIV |

- Same class-level protocol as `sota_lowmem_comparison.md`: 10,000 bootstrap resamples over the 30 classes, two-sided Wilcoxon signed-rank test, and Holm correction. EQUIV = entire 95% CI inside [-0.50, +0.50] pp; otherwise WIN/LOSS require 95% CI excluding 0 and Holm p < 0.05.

## 3. MVTec AD (15 classes) + VisA (12 classes) (Dev-27): Compressing SubspaceAD-G

| Method | Raw KiB | Comp. vs FP32 | Cols | MVTec AUPRO@5 | VisA AUPRO@5 | Dev-27 Macro | Δ vs FP32 (pp) | Pixel AP | I-AUROC | Load ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SubspaceAD-G (FP32 ref) | 5,842.2 | 1.0× | 973 | 83.85 | 87.28 | 85.57 | +0.00 | 57.12 | 98.69 | 0.00 |
| PCA-FP16 @ full rank | 2,921.4 | 2.0× | 973 | 83.85 | 87.28 | 85.57 | +0.00 | 57.12 | 98.69 | 14.22 |
| Comp-FP16 @ full rank | 1,693.2 | 3.5× | 563 | 83.85 | 87.28 | 85.57 | +0.00 | 57.12 | 98.69 | 7.87 |
| Comp-LDCT-GPTQ4 ★ @ full rank | 427.0 | 13.7× | 563 | 83.84 | 87.26 | 85.55 | -0.02 | 57.05 | 98.68 | 12.52 |
| Comp-LDCT-GPTQ4 ★ @ 512 KiB | 425.4 | 13.7× | 561 | 83.84 | 87.26 | 85.55 | -0.02 | 57.05 | 98.68 | 11.43 |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB | 255.3 | 22.9× | 335 | 83.83 | 87.02 | 85.43 | -0.14 | 56.90 | 98.71 | 5.59 |
| Comp-LDCT-GPTQ4 ★ @ 128 KiB | 127.5 | 45.8× | 165 | 83.27 | 86.00 | 84.63 | -0.93 | 55.79 | 98.54 | 5.66 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | 63.6 | 91.9× | 80 | 82.55 | 84.84 | 83.70 | -1.87 | 54.38 | 98.46 | 5.57 |
| Comp-INT8 @ full rank | 849.4 | 6.9× | 563 | 83.85 | 87.28 | 85.57 | +0.00 | 57.12 | 98.69 | 6.46 |
| Comp-INT8 @ 256 KiB | 255.7 | 22.8× | 168 | 83.24 | 86.06 | 84.65 | -0.92 | 55.81 | 98.60 | 2.29 |
| Comp-LDCT-RTN4 @ full rank | 427.0 | 13.7× | 563 | 83.72 | 86.98 | 85.35 | -0.22 | 56.84 | 98.75 | 7.09 |
| Comp-LDCT-RTN4 @ 256 KiB | 255.3 | 22.9× | 335 | 83.64 | 86.37 | 85.01 | -0.56 | 56.59 | 98.78 | 4.89 |
| Comp-LDCT-RTN4 @ 128 KiB | 127.5 | 45.8× | 165 | 82.93 | 84.80 | 83.87 | -1.70 | 55.37 | 98.62 | 3.41 |
| Comp-LDCT-RTN4 @ 64 KiB | 63.6 | 91.9× | 80 | 81.51 | 81.80 | 81.66 | -3.91 | 53.17 | 98.19 | 2.72 |
| PCA-LDCT-GPTQ4 @ 256 KiB | 255.3 | 22.9× | 335 | 83.27 | 86.21 | 84.74 | -0.82 | 55.05 | 98.22 | 5.71 |
| PCA-LDCT-GPTQ4 @ 128 KiB | 127.5 | 45.8× | 165 | 82.66 | 84.63 | 83.65 | -1.92 | 52.94 | 97.40 | 5.72 |
| PCA-LDCT-GPTQ4 @ 64 KiB | 63.6 | 91.9× | 80 | 81.40 | 81.20 | 81.30 | -4.26 | 49.02 | 96.26 | 2.70 |
| Comp-Oracle-FP32 @ 256 KiB | 2,016.0 | 2.9× | 335 | 83.82 | 87.07 | 85.45 | -0.12 | 56.88 | 98.73 | 0.00 |
| Comp-Oracle-FP32 @ 128 KiB | 996.0 | 5.9× | 165 | 83.19 | 86.07 | 84.63 | -0.93 | 55.86 | 98.59 | 0.00 |
| Comp-Oracle-FP32 @ 64 KiB | 486.0 | 12.0× | 80 | 82.39 | 84.95 | 83.67 | -1.89 | 54.50 | 98.52 | 0.00 |

- Equal-dataset Dev-27 macro = 0.5 × MVTec AD + 0.5 × VisA (27/27 classes on Tesla T4). Uncompressed parity vs `sota_lowmem_comparison.md`: MVTec AD 83.85 vs 83.79 (Δ = +0.06 pp), VisA 87.28 vs 87.18 (Δ = +0.10 pp). `Comp. vs FP32` is the total-storage ratio mean(FP32 KiB) / mean(Raw KiB).
- Comp-LDCT-GPTQ4 ★ matches uncompressed SubspaceAD-G at full rank (85.55 vs 85.57, 13.7× smaller) and 256 KiB (85.43, 22.9× smaller), and remains EQUIV to the unquantized FP32 same-column Oracle at every budget down to 64 KiB (83.70 vs 83.67, 91.9× smaller).

## 4. Dev-27 (27 classes): Paired image-cluster bootstrap contrasts (AUPRO@5)

| Contrast | Δ (pp) | 95% Boot CI | W/T/L | p (sign-flip, Holm) | verdict (±0.50 pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ @ full rank vs SubspaceAD-G (FP32 ref) | -0.02 | [-0.04, +0.01] | 1/26/0 | 1.0000 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 512 KiB vs SubspaceAD-G (FP32 ref) | -0.02 | [-0.04, +0.01] | 1/26/0 | 1.0000 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB vs SubspaceAD-G (FP32 ref) | -0.14 | [-0.23, -0.04] | 1/24/2 | 1.0000 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 128 KiB vs SubspaceAD-G (FP32 ref) | -0.93 | [-1.25, -0.58] | 3/12/12 | 0.0075 | LOSS |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB vs SubspaceAD-G (FP32 ref) | -1.87 | [-2.40, -1.26] | 2/4/21 | 0.0075 | LOSS |
| Comp-LDCT-GPTQ4 ★ @ full rank vs PCA-FP16 @ full rank | -0.02 | [-0.04, +0.01] | 1/26/0 | 1.0000 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB vs PCA-LDCT-GPTQ4 @ 256 KiB | +0.68 | [+0.37, +1.02] | 13/8/6 | 1.0000 | INCONC |
| Comp-LDCT-GPTQ4 ★ @ 128 KiB vs PCA-LDCT-GPTQ4 @ 128 KiB | +0.99 | [+0.41, +1.61] | 15/6/6 | 1.0000 | INCONC |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB vs PCA-LDCT-GPTQ4 @ 64 KiB | +2.39 | [+1.56, +3.33] | 16/5/6 | 1.0000 | INCONC |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB vs Comp-LDCT-RTN4 @ 256 KiB | +0.42 | [+0.31, +0.53] | 10/16/1 | 0.1374 | INCONC |
| Comp-LDCT-GPTQ4 ★ @ 128 KiB vs Comp-LDCT-RTN4 @ 128 KiB | +0.77 | [+0.59, +0.97] | 13/9/5 | 0.1020 | INCONC |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB vs Comp-LDCT-RTN4 @ 64 KiB | +2.04 | [+1.72, +2.36] | 20/4/3 | 0.0075 | WIN |
| Comp-LDCT-GPTQ4 ★ @ 256 KiB vs Comp-Oracle-FP32 @ 256 KiB | -0.02 | [-0.07, +0.03] | 1/24/2 | 1.0000 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 128 KiB vs Comp-Oracle-FP32 @ 128 KiB | +0.00 | [-0.07, +0.07] | 1/24/2 | 1.0000 | EQUIV |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB vs Comp-Oracle-FP32 @ 64 KiB | +0.03 | [-0.10, +0.14] | 2/23/2 | 1.0000 | EQUIV |

- Paired image-cluster bootstrap (10,000 resamples) + class-level W/T/L and Holm-adjusted sign-flip p-values from `data/subspacead_g/subspacead_g_dev27_contrasts.csv`. Uses the exact same unified verdict rule as Section 2: EQUIV = entire 95% Boot CI inside [-0.50, +0.50] pp; otherwise WIN / LOSS require 95% Boot CI excluding 0 AND Holm p < 0.05 (contrasts whose Boot CI excludes 0 but have class-level Holm p >= 0.05 are reported conservatively as INCONC).
- At 64 KiB on D = 1,536, Comp-LDCT-GPTQ4 ★ beats Comp-LDCT-RTN4 by +2.04 pp (WIN, Holm p = 0.0075, 20/4/3) and is +2.39 pp above PCA-LDCT-GPTQ4 (95% image-cluster Boot CI [+1.56, +3.33], class-level Holm p = 1.0000 -> INCONC, 16/5/6).

## Notes

- Both Dev-27 (27/27) and Real-IAD (30/30) confirm that Comp-LDCT-GPTQ4 ★ transfers cleanly as a drop-in compressor to a stronger, higher-dimensional (D = 1,536) backbone without changing the codec recipe.
- Single-device Tesla T4 latency and peak VRAM for SubspaceAD-G (uncompressed vs 256 KiB / full-rank compressed) are in [latency_vram_same_gpu.md](latency_vram_same_gpu.md); paired 64 KiB GPTQ4 vs. peak RTN4 vs. FP32 oracle control on Real-IAD (90.17 vs 88.59 vs 90.25 AUPRO@5) is in [realiad_followup.md](realiad_followup.md).
