# Real-IAD: three seeds and same-feature compression baselines

Extra Real-IAD runs added on 2026-12-15, after the seed-0 results of [sota_lowmem_comparison.md](sota_lowmem_comparison.md) had been seen. Same harness (code id `dbe3cac3c36a`), splits, frame and scoring; four Kaggle notebooks on Tesla T4. Per-class rows: `data/sota_lowmem/sota_lowmem_seeds_per_class.csv` and `data/sota_lowmem/sota_lowmem_realiad_extra_per_class.csv`.

Neither set was planned before Real-IAD was seen; they answer reviewer-style questions (seed variance, and whether a simpler codec on the same features would do as well) and do not change the pre-registered primary test.

## Real-IAD, 30 classes: three seeds of the stochastic methods, AUPRO@5 (Comp-LDCT-GPTQ4 ★ is deterministic: 89.16)

| Method | seed 0 | seed 1 | seed 2 | 3-seed mean | SD over seeds | Comp-LDCT-GPTQ4 ★ minus 3-seed mean (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LocalSubspaceAD-B (re-implemented) | 87.09 | 86.50 | 86.80 | 86.80 | 0.29 | +2.36 | [+0.09, +4.70] | 19/30 | 0.0549 | INCONC |
| PatchCore WRN50 1% | 70.22 | 70.23 | 70.25 | 70.23 | 0.01 | +18.92 | [+15.31, +22.58] | 30/30 | < 0.0001 | WIN |
| STFPM-MobileNetV2 | 64.15 | 63.86 | 63.95 | 63.99 | 0.15 | +25.17 | [+21.37, +28.91] | 30/30 | < 0.0001 | WIN |
| PatchCore-Edge ‡ | 55.51 | 55.51 | 55.51 | 55.51 | 0.00 | +33.65 | [+28.84, +38.36] | 30/30 | < 0.0001 | WIN |
| PaDiM-Edge | 43.14 | 42.65 | 42.83 | 42.87 | 0.25 | +46.28 | [+40.93, +51.56] | 30/30 | < 0.0001 | WIN |
| PatchCore-Lite (paper formula) ‡ | 35.05 | 35.05 | 35.05 | 35.05 | 0.00 | +54.11 | [+48.80, +59.02] | 30/30 | < 0.0001 | WIN |
| PaDiM-Lite | 19.34 | 18.57 | 19.19 | 19.03 | 0.41 | +70.12 | [+65.49, +74.45] | 30/30 | < 0.0001 | WIN |

- Seed columns are 30-class means; the contrast uses, per class, the mean of the three seeds. Classes are the unit (10,000 bootstrap resamples, Wilcoxon, Holm over the 7 methods); WIN / LOSS need the CI to exclude 0 and p (Holm) < 0.05; EQUIV = CI inside ±0.50 pp.
- ‡ Seeds 1 and 2 give exactly the seed-0 result on every class: the seed does not change this method's result in the harness, so it counts as deterministic, not as three independent seeds.
- LocalSubspaceAD-B seeds come from the add-on (seed 0 there matches the main-table run within 0.02 pp per class).

## Real-IAD, 30 classes: compression baselines on the same DINOv2-B features

| Method | per class KiB | AUPRO@5 | AUPRO@30 | Pixel AP | Pixel AUROC | I-AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA-FP16 (full rank, not compressed) | 1,691.7 | 90.19 | 97.35 | 44.00 | 99.11 | 87.88 |
| Comp-LDCT-GPTQ4 ★ | 64.0 | 89.16 | 97.11 | 40.28 | 99.06 | 87.59 |
| RP-PCA-Tight-FP16 @ 64 KiB | 63.5 | 88.62 | 96.85 | 43.14 | 98.92 | 86.32 |
| PCA-LDCT-GPTQ4 @ 64 KiB | 64.0 | 86.19 | 96.11 | 39.71 | 98.58 | 81.23 |
| Coreset-PQ16 @ 64 KiB | 64.0 | 48.97 | 75.97 | 12.34 | 91.23 | 65.23 |

- Every arm scores the same DINOv2-B/14 tokens (blocks 5-8, 392+784) with the same scoring code; only the per-class bank differs. PCA-FP16 keeps all top components in FP16 (the uncompressed reference). Comp-LDCT-GPTQ4 ★ here reproduces the main-table run (max class difference 0.0003 pp).

## Real-IAD, same features: Comp-LDCT-GPTQ4 ★ minus each arm, AUPRO@5

| Arm | difference (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PCA-FP16 (full rank, not compressed) | -1.03 | [-1.26, -0.82] | 1/30 | < 0.0001 | LOSS |
| RP-PCA-Tight-FP16 @ 64 KiB | +0.54 | [+0.01, +1.13] | 16/30 | 0.2801 | INCONC |
| PCA-LDCT-GPTQ4 @ 64 KiB | +2.96 | [+1.40, +4.73] | 20/30 | 0.0075 | WIN |
| Coreset-PQ16 @ 64 KiB | +40.19 | [+32.31, +48.44] | 30/30 | < 0.0001 | WIN |

- Same test procedure as above; Holm over the 4 arms.

## Real-IAD, same features: Comp-LDCT-GPTQ4 ★ minus each arm, I-AUROC

| Arm | difference (pp) | 95% bootstrap CI | classes won | p (Wilcoxon, Holm) | verdict |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PCA-FP16 (full rank, not compressed) | -0.29 | [-0.58, -0.00] | 8/30 | 0.0099 | LOSS |
| RP-PCA-Tight-FP16 @ 64 KiB | +1.28 | [+0.73, +1.85] | 26/30 | < 0.0001 | WIN |
| PCA-LDCT-GPTQ4 @ 64 KiB | +6.36 | [+4.67, +8.15] | 29/30 | < 0.0001 | WIN |
| Coreset-PQ16 @ 64 KiB | +22.36 | [+18.34, +26.57] | 29/30 | < 0.0001 | WIN |

- Same test procedure as above; Holm over the 4 arms.
