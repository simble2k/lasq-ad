# Real-IAD (30 classes): paired GPTQ4 vs. RTN4 vs. FP32 oracle at 64 and 16 KiB

Post-hoc 30-class Real-IAD paired ablation isolating GPTQ vs. plain rounding (`Comp-LDCT-RTN4`) and the unquantized same-column FP32 oracle (`Comp-FP32`) at both 64 KiB (80 cols/scale) and 16 KiB (16 cols/scale) on identical DINOv2-B/14 (392+784 px, blocks 5-8) tokens.

Source: `data/sota_lowmem/realiad_gptq4_vs_rtn4_per_class.csv` (30 classes x 6 arms = 180 rows, Kaggle T4x2); runner: `experiments/run_realiad_gptq4_vs_rtn4.py`.

## 1. Real-IAD 30-class means (all 5 camera views pooled per class)

| Method | KiB | AUPRO@5 | AUPRO@30 | Pixel AP | I-AUROC | Normal-energy ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | 64.0 | 89.15 | 97.10 | 40.14 | 87.56 | 1.11x |
| Comp-FP32 oracle (80 cols/scale) | 483.0 | 89.24 | 97.14 | 40.13 | 87.70 | 1.00x |
| Comp-LDCT-RTN4 @ 64 KiB | 64.0 | 88.76 | 96.92 | 39.90 | 87.41 | 1.75x |
| Comp-LDCT-GPTQ4 ★ @ 16 KiB | 15.7 | 81.90 | 94.71 | 29.45 | 83.24 | 1.31x |
| Comp-FP32 oracle (16 cols/scale) | 99.0 | 81.29 | 94.52 | 28.93 | 83.35 | 1.00x |
| Comp-LDCT-RTN4 @ 16 KiB | 15.7 | 73.89 | 91.22 | 25.07 | 80.00 | 2.89x |

- 64 KiB parity vs. `sota_lowmem_comparison.md`: 89.15 vs. 89.16 AUPRO@5 (-0.01 pp), 40.14 vs. 40.28 Pixel AP (-0.14 pp), 87.56 vs. 87.59 I-AUROC (-0.03 pp); small offset comes from single-pass FP16 224x224 map buffering shared identically across all 6 arms.
- FP32 oracles store FP16 means (483.0 KiB at 80 cols, 99.0 KiB at 16 cols).

## 2. Paired contrasts on AUPRO@5 (class-level bootstrap + Wilcoxon + Holm across 4 contrasts)

| Contrast | Delta (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict (+/-0.50 pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ minus Comp-LDCT-RTN4 @ 64 KiB | +0.39 | [+0.07, +0.73] | 19/30 | 0.1153 | INCONC |
| Comp-LDCT-GPTQ4 ★ minus Comp-FP32 oracle @ 64 KiB | -0.09 | [-0.18, -0.00] | 11/30 | 0.1519 | EQUIV |
| Comp-LDCT-GPTQ4 ★ minus Comp-LDCT-RTN4 @ 16 KiB | +8.00 | [+6.26, +9.79] | 29/30 | < 0.0001 | WIN |
| Comp-LDCT-GPTQ4 ★ minus Comp-FP32 oracle @ 16 KiB | +0.61 | [+0.12, +1.11] | 19/30 | 0.1153 | INCONC |

- At 64 KiB, Comp-LDCT-GPTQ4 ★ is EQUIV to its 80-column FP32 oracle (-0.09 pp) and cuts 85% of excess normal energy over Comp-LDCT-RTN4 (ratio 1.75x -> 1.11x; +0.39 pp, 19/30 classes, Holm p = 0.1153 -> INCONC).
- At 16 KiB, Comp-LDCT-RTN4 collapses to 73.89% (ratio 2.89x), while Comp-LDCT-GPTQ4 ★ retains 81.90% — a +8.00 pp WIN (29/30 classes, Holm p < 0.0001; +4.38 pp Pixel AP, +3.24 pp I-AUROC).
