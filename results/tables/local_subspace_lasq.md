# Local-Subspace LASQ-AD across Dev-27 (27 classes) and Real-IAD (30 classes), 16-256 KiB

Consolidated post-hoc study evaluating whether the LASQ-AD codec (complement + left DCT + covariance-weighted GPTQ) transfers to compressed local subspaces across 16-256 KiB and 4/3/2-bit precision on Dev-27 (15 MVTec AD + 12 VisA, 87 arms, Kaggle T4x2) and Real-IAD (all 30 classes, 5 views pooled, 35 arms across 5 Colab T4 + 1 Kaggle T4x2 shards).

Sources: `data/benchmark_100pct/local_subspace_dev27_{per_class.csv,summary.json}` (2,349 rows) and `data/sota_lowmem/local_subspace_realiad_{per_class.csv,summary.json}` (1,050 rows); unified single-file runner: `experiments/run_local_subspace_lasq.py`.

## 1. Real-IAD (30 classes): Consolidated budget frontier (16-256 KiB) & reference baselines

| Method | KiB | Cols (c0/c1) | K (k0/k1) | AUPRO@5 | Small-A5 | Pixel AP | I-AUROC | Multi-Part A5 | Smooth A5 | Ratio | ||Delta||_2<1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global Comp-LDCT-GPTQ4 ★ (16 KiB) | 15.8 | 16/16 | 1/1 | 81.86 | 76.47 | 29.37 | 83.17 | 77.51 | 81.52 | 1.30x | 100.0% |
| Local Hybrid K=1/4, 4-bit GPTQ (16 KiB) | 15.9 | 9/4 | 1/4 | 67.75 | 60.03 | 15.00 | 77.34 | 60.99 | 66.17 | 1.72x | 100.0% |
| Local Hybrid K=1/4, 2-bit GPTQ (16 KiB) | 16.0 | 18/8 | 1/4 | 77.72 | 72.87 | 26.90 | 80.51 | 67.25 | 78.92 | 7.73x | 72.1% |
| Local Hybrid K=1/4, 2-bit RTN (16 KiB) | 16.0 | 18/8 | 1/4 | 28.14 | 28.20 | 3.69 | 54.48 | 18.06 | 28.52 | 53.48x | 100.0% |
| Local Hybrid K=1/8, 2-bit GPTQ (32 KiB) | 31.9 | 46/9 | 1/8 | 82.99 | 78.16 | 32.32 | 83.80 | 76.63 | 82.53 | 6.55x | 45.4% |
| Global Comp-LDCT-GPTQ4 ★ (64 KiB, main) | 64.0 | 80/80 | 1/1 | 89.18 | 85.59 | 40.16 | 87.58 | 87.60 | 88.47 | 1.11x | 100.0% |
| Global 784-only Comp-LDCT-GPTQ4 (64 KiB) | 63.7 | 0/164 | 0/1 | 89.58 | 87.14 | 43.07 | 86.68 | 86.13 | 89.31 | 1.08x | 100.0% |
| Local Hybrid K=1/8, 4-bit GPTQ (64 KiB) | 63.8 | 48/12 | 1/8 | 83.22 | 77.22 | 28.71 | 84.72 | 81.37 | 79.86 | 1.32x | 100.0% |
| Local Hybrid K=1/8, 2-bit GPTQ (64 KiB, best local 64K) | 63.9 | 95/24 | 1/8 | 87.70 | 83.95 | 38.31 | 86.43 | 84.28 | 86.48 | 3.71x | 13.8% |
| Local Hybrid K=1/16, 4-bit GPTQ (64 KiB) | 63.8 | 48/5 | 1/16 | 80.51 | 73.59 | 25.91 | 83.98 | 79.99 | 77.58 | 1.54x | 100.0% |
| Local Hybrid K=1/16, 4-bit RTN (64 KiB) | 63.8 | 48/5 | 1/16 | 71.88 | 65.73 | 21.77 | 79.80 | 63.21 | 71.82 | 5.35x | 100.0% |
| Local Hybrid K=1/16, FP32 Oracle (64 KiB cols) | 435.0 | 48/5 | 1/16 | 80.53 | 73.13 | 25.15 | 84.24 | 82.09 | 75.99 | 1.00x | 100.0% |
| Local Hybrid K=1/16, 2-bit GPTQ (64 KiB) | 63.8 | 95/10 | 1/16 | 85.58 | 80.85 | 35.44 | 85.75 | 82.16 | 84.37 | 6.09x | 45.7% |
| Local Hybrid K=1/16, 2-bit RTN (64 KiB) | 63.8 | 95/10 | 1/16 | 51.53 | 49.61 | 8.02 | 64.74 | 35.66 | 53.73 | 47.71x | 86.7% |
| Local Hybrid K=1/16, 4-bit GPTQ, nearest routing (64 KiB) | 63.8 | 48/5 | 1/16 | 79.58 | 72.84 | 24.11 | 83.57 | 79.63 | 75.84 | 1.54x | 100.0% |
| Local 784-only K=16, 4-bit GPTQ (64 KiB) | 62.3 | 0/8 | 0/16 | 74.25 | 67.34 | 18.99 | 81.16 | 71.06 | 69.28 | 1.69x | 100.0% |
| Local 784-only K=16, 2-bit GPTQ (64 KiB) | 62.5 | 0/16 | 0/16 | 85.17 | 80.92 | 34.44 | 85.73 | 81.68 | 83.63 | 7.05x | 76.5% |
| Local Asym K=4/16, 4-bit GPTQ (64 KiB) | 63.8 | 10/5 | 4/16 | 73.16 | 64.87 | 17.77 | 80.61 | 70.54 | 69.07 | 1.72x | 100.0% |
| Local Sym K=8/8, 4-bit GPTQ (64 KiB) | 63.8 | 5/11 | 8/8 | 75.39 | 68.41 | 19.81 | 80.88 | 73.57 | 67.80 | 1.70x | 100.0% |
| Local Hybrid K=1/16, 4-bit GPTQ (128 KiB) | 127.9 | 106/12 | 1/16 | 85.24 | 79.28 | 31.70 | 86.34 | 84.89 | 82.46 | 1.31x | 100.0% |
| Local Hybrid K=1/16, 2-bit GPTQ (128 KiB) | 127.1 | 183/25 | 1/16 | 88.95 | 85.21 | 40.91 | 87.73 | 87.45 | 87.55 | 3.50x | 12.1% |
| Global Comp-LDCT-GPTQ4 ★ (256 KiB cap, full comp.) | 158.4 | 192/219 | 1/1 | 90.14 | 86.94 | 44.01 | 87.78 | 88.35 | 89.42 | 1.06x | 100.0% |
| Local Hybrid K=1/32, 4-bit GPTQ (256 KiB) | 252.1 | 190/13 | 1/32 | 86.63 | 81.00 | 34.29 | 87.55 | 87.51 | 82.74 | 1.29x | 100.0% |
| Local Hybrid K=1/32, 2-bit GPTQ (256 KiB, best local) | 252.8 | 192/31 | 1/32 | 90.02 | 85.97 | 44.24 | 89.20 | 89.68 | 88.15 | 3.21x | 3.3% |
| Local Hybrid K=1/64, 4-bit GPTQ (256 KiB) | 246.4 | 190/5 | 1/64 | 84.87 | 78.64 | 31.71 | 86.98 | 86.36 | 81.37 | 1.50x | 100.0% |
| Local 784-only K=64, 4-bit GPTQ (256 KiB) | 243.1 | 0/8 | 0/64 | 80.32 | 73.25 | 27.01 | 85.50 | 82.66 | 74.30 | 1.70x | 100.0% |
| Local Asym K=4/32, 4-bit GPTQ (256 KiB) | 255.2 | 53/12 | 4/32 | 86.14 | 80.36 | 33.24 | 87.60 | 87.30 | 82.41 | 1.34x | 100.0% |
| Ref: Comp-INT8 (256 KiB, SOTA CSV) | 252.6 | full | 1/1 | 90.03 |  | 43.06 | 87.94 | 88.57 | 89.30 |  |  |
| Ref: LocalSubspaceAD-B (76.5 MiB, uncompressed) | 76,524.4 | full | 0/128 | 87.09 |  | 37.30 | 89.57 | 93.32 | 77.71 | 1.00x |  |
| Ref: SubspaceAD-G (5.7 MiB, DINOv2-G) | 5,857.2 | full | 0/1 | 91.38 |  | 46.31 | 90.21 | 91.72 | 88.28 | 1.00x |  |

- At <= 64 KiB, global Comp-LDCT-GPTQ4 ★ (89.18 AUPRO@5, 40.16 Pixel AP, 87.58 I-AUROC) remains strictly better than every local-subspace configuration (best local at 64 KiB: 87.70 AUPRO@5, -1.48 pp LOSS). Local 4-bit GPTQ at 64 KiB (80.51) matches its same-column FP32 oracle (80.53, -0.02 pp), proving the loss at <= 64 KiB comes from K-way column starvation (only 5-12 cols/cluster) rather than quantization error.
- At 256 KiB, trading precision for complement columns via 2-bit Hybrid Local (`hyb_k32_b2_gptq_256k`, 252.8 KiB, K=1/32, 192/31 cols, 303x smaller than LocalSubspaceAD-B) reaches 90.02 AUPRO@5, 44.24 Pixel AP (highest of all 35 arms), and 89.20 I-AUROC (+1.41 pp WIN vs global 256 KiB on 25/30 classes; +1.61 pp WIN vs global 64 KiB on 26/30).
- Theoretical caveat: all 4-bit local arms keep ||Delta||_2 < 1 on 100% of clusters, whereas 2-bit local arms operate empirically outside Proposition 1's explicit ||Delta||_2 < 1 regime (3.3% of clusters for `hyb_k32_b2_gptq_256k`, mean ||Delta||_2 = 1.555, ratio 3.21x).

## 2. Real-IAD (30 classes): Multi-Part (7 classes) vs. Smooth (6 classes) subgroup breakdown

| Method | KiB | MP AUPRO@5 | MP Pixel AP | MP I-AUROC | SM AUPRO@5 | SM Pixel AP | SM I-AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global Comp-LDCT-GPTQ4 ★ (64 KiB) | 64.0 | 87.60 | 38.95 | 84.62 | 88.47 | 40.22 | 88.18 |
| Global Comp-LDCT-GPTQ4 ★ (256 KiB cap) | 158.4 | 88.35 | 42.77 | 84.68 | 89.42 | 43.56 | 88.08 |
| Local Hybrid K=1/8, 2-bit GPTQ (64 KiB) | 63.9 | 84.28 | 35.49 | 82.31 | 86.48 | 34.07 | 86.28 |
| Local Hybrid K=1/16, 2-bit GPTQ (128 KiB) | 127.1 | 87.45 | 39.86 | 85.15 | 87.55 | 36.79 | 87.71 |
| Local Hybrid K=1/32, 2-bit GPTQ (256 KiB) | 252.8 | 89.68 | 44.79 | 88.29 | 88.15 | 38.26 | 88.67 |
| Ref: LocalSubspaceAD-B (uncompressed, K=128) | 76,524.4 | 93.32 | 44.33 | 92.03 | 77.71 | 24.91 | 85.32 |

- Multi-Part (7 classes): switch, audiojack, pcb, regulator, transistor1, usb, terminalblock. Smooth (6 classes): porcelain_doll, phone_battery, plastic_plug, rolled_strip_base, toothbrush, fire_hood.
- `hyb_k32_b2_gptq_256k` lifts Multi-Part AUPRO@5 from 88.35 to 89.68 (+1.32 pp WIN, 6/7) and Multi-Part I-AUROC from 84.68 to 88.29 (+3.62 pp WIN, 7/7; e.g. terminalblock +9.63 pp, regulator +7.27 pp) while keeping Smooth AUPRO@5 at 88.15 (+10.44 pp above LocalSubspaceAD-B's 77.71 collapse on 6/6 smooth classes). It still trails uncompressed K=128 LocalSubspaceAD-B (93.32) on Multi-Part AUPRO@5 by -3.64 pp.

## 3. Real-IAD (30 classes): Paired class-level statistical contrasts (Wilcoxon + Holm, +/-0.50 pp)

| Family | Contrast | Delta (pp) | 95% CI | Won | p (Holm) | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| realiad_gptq_vs_rtn_oracle | hyb_16k_k4_b2_gptq_vs_rtn | +49.58 | [+44.53, +54.59] | 30/30 | < 0.0001 | WIN |
| realiad_gptq_vs_rtn_oracle | hyb_64k_k16_b4_gptq_vs_rtn | +8.63 | [+6.61, +10.78] | 28/30 | < 0.0001 | WIN |
| realiad_gptq_vs_rtn_oracle | hyb_64k_k16_b2_gptq_vs_rtn | +34.05 | [+30.35, +37.81] | 30/30 | < 0.0001 | WIN |
| realiad_gptq_vs_rtn_oracle | hyb_64k_k16_b4_gptq_vs_oracle | -0.02 | [-0.71, +0.69] | 14/30 | 0.7000 | INCONC |
| realiad_bitwidth_2b_vs_4b | hyb_16k_k4_b2_vs_b4 | +9.97 | [+8.01, +12.13] | 30/30 | < 0.0001 | WIN |
| realiad_bitwidth_2b_vs_4b | hyb_32k_k8_b2_vs_b4 | +6.99 | [+5.25, +8.73] | 29/30 | < 0.0001 | WIN |
| realiad_bitwidth_2b_vs_4b | hyb_64k_k8_b2_vs_b4 | +4.48 | [+3.31, +5.71] | 29/30 | < 0.0001 | WIN |
| realiad_bitwidth_2b_vs_4b | hyb_64k_k16_b2_vs_b4 | +5.07 | [+3.84, +6.42] | 29/30 | < 0.0001 | WIN |
| realiad_bitwidth_2b_vs_4b | hyb_128k_k16_b2_vs_b4 | +3.71 | [+2.81, +4.70] | 29/30 | < 0.0001 | WIN |
| realiad_bitwidth_2b_vs_4b | hyb_256k_k32_b2_vs_b4 | +3.38 | [+2.46, +4.40] | 29/30 | < 0.0001 | WIN |
| realiad_bitwidth_2b_vs_4b | s784_64k_k16_b2_vs_b4 | +10.93 | [+9.13, +12.80] | 30/30 | < 0.0001 | WIN |
| realiad_local_vs_global | hyb64k_k8b2_vs_glob64k_A5 | -1.48 | [-2.33, -0.77] | 8/30 | 0.0010 | LOSS |
| realiad_local_vs_global | hyb128k_k16b2_vs_glob64k_A5 | -0.23 | [-0.64, +0.21] | 12/30 | 0.4926 | INCONC |
| realiad_local_vs_global | hyb256k_k32b2_vs_glob64k_A5 | +0.84 | [+0.24, +1.46] | 21/30 | 0.0201 | WIN |
| realiad_local_vs_global | hyb256k_k32b2_vs_glob256k_A5 | -0.12 | [-0.64, +0.40] | 15/30 | 1.0000 | INCONC |
| realiad_local_vs_global | hyb256k_k32b2_vs_glob256k_PAP | +0.23 | [-1.36, +1.78] | 16/30 | 1.0000 | INCONC |
| realiad_local_vs_global | hyb256k_k32b2_vs_glob256k_IAUC | +1.41 | [+0.66, +2.29] | 25/30 | 0.0007 | WIN |
| realiad_local_vs_global | hyb256k_k32b2_vs_glob64k_IAUC | +1.61 | [+0.82, +2.46] | 26/30 | 0.0003 | WIN |
| realiad_local_vs_baselines | hyb256k_k32b2_vs_CompINT8_256k_A5 | -0.01 | [-0.52, +0.51] | 15/30 | 0.8559 | INCONC |
| realiad_local_vs_baselines | hyb256k_k32b2_vs_CompINT8_256k_IAUC | +1.25 | [+0.51, +2.08] | 25/30 | 0.0013 | WIN |
| realiad_local_vs_baselines | hyb256k_k32b2_vs_LocalSubAD_B_A5 | +2.93 | [+1.06, +4.83] | 19/30 | 0.0298 | WIN |
| realiad_local_vs_baselines | hyb256k_k32b2_vs_LocalSubAD_B_PAP | +6.93 | [+3.26, +10.64] | 23/30 | 0.0049 | WIN |
| realiad_local_vs_baselines | hyb256k_k32b2_vs_LocalSubAD_B_IAUC | -0.37 | [-1.56, +0.84] | 14/30 | 0.8559 | INCONC |
| realiad_multipart_7cls | MP7_hyb256k_k32b2_vs_glob256k_A5 | +1.33 | [+0.53, +2.19] | 6/7 | 0.0469 | WIN |
| realiad_multipart_7cls | MP7_hyb256k_k32b2_vs_glob256k_IAUC | +3.62 | [+1.62, +6.14] | 7/7 | 0.0469 | WIN |
| realiad_multipart_7cls | MP7_hyb256k_k32b2_vs_LocalSubAD_B_A5 | -3.64 | [-5.23, -2.19] | 0/7 | 0.0469 | LOSS |
| realiad_smooth_6cls | SM6_hyb256k_k32b2_vs_LocalSubAD_B_A5 | +10.44 | [+8.79, +12.69] | 6/6 | 0.0312 | WIN |
| realiad_routing | routing_top2_vs_nearest_64k_A5 | +0.93 | [+0.55, +1.32] | 25/30 | < 0.0001 | WIN |
| realiad_routing | routing_top2_vs_nearest_64k_PAP | +1.81 | [+1.03, +2.62] | 23/30 | < 0.0001 | WIN |

- GPTQ transfers decisively to local subspaces: +49.58 pp (16 KiB 2-bit, 30/30), +34.05 pp (64 KiB 2-bit, 30/30), and +8.63 pp (64 KiB 4-bit, 28/30) over peak RTN, while matching its 64 KiB FP32 oracle (-0.02 pp). Trading 4-bit -> 2-bit at fixed (K, budget) gains +3.38 to +10.93 pp across all 7 pairs (29-30/30 classes, WIN).

## 4. Dev-27 (27 classes, 100%-train): Consolidated frontier, uncompressed ceilings & 64 KiB design ablations

| Method / ablation | KiB | Cols (c0/c1) | MVTec A5 | VisA A5 | Dev-27 A5 | Pixel AP | I-AUROC | Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global Comp-LDCT-GPTQ4 ★ (16 KiB) | 15.8 | 16/16 | 78.46 | 78.10 | 78.28 | 49.50 | 95.41 | 1.32x |
| Global Comp-LDCT-GPTQ4 ★ (64 KiB) | 64.0 | 80/80 | 83.35 | 85.43 | 84.39 | 55.06 | 97.36 | 1.11x |
| Global Comp-LDCT-GPTQ4 ★ (256 KiB cap) | 158.9 | 193/219 | 83.52 | 86.74 | 85.13 | 54.63 | 97.36 | 1.06x |
| Uncompressed FP32 Local 784 K=16 (ceiling) | 12,783.6 | 0/265 | 84.40 | 86.81 | 85.60 | 54.85 | 97.64 | 1.00x |
| Uncompressed FP32 Local 784 K=32 (ceiling) | 25,290.4 | 0/262 | 84.63 | 87.13 | 85.88 | 55.32 | 97.92 | 1.00x |
| Uncompressed FP32 Local 784 K=64 (ceiling) | 49,473.6 | 0/257 | 84.73 | 87.32 | 86.02 | 56.11 | 98.24 | 1.00x |
| Uncompressed FP32 Local Hybrid K=1/16 (ceiling) | 13,365.5 | 193/265 | 84.27 | 87.42 | 85.84 | 55.48 | 97.83 | 1.00x |
| Local Hybrid K=1/4, 2-bit GPTQ (16 KiB) | 16.0 | 18/8 | 75.53 | 73.93 | 74.73 | 42.31 | 94.93 | 7.42x |
| Local Hybrid K=1/4, 2-bit RTN (16 KiB) | 16.0 | 18/8 | 35.02 | 25.73 | 30.37 | 10.99 | 66.96 | 51.09x |
| Local Hybrid K=1/8, 2-bit GPTQ (64 KiB) | 63.9 | 95/24 | 82.58 | 84.07 | 83.33 | 52.06 | 96.69 | 3.64x |
| Local Hybrid K=1/16, 4-bit GPTQ (64 KiB, default) | 63.8 | 48/5 | 77.63 | 75.46 | 76.55 | 44.65 | 94.98 | 1.49x |
| Local Hybrid K=1/16, 4-bit RTN (64 KiB) | 63.8 | 48/5 | 72.59 | 62.38 | 67.49 | 38.60 | 92.11 | 4.62x |
| Local Hybrid K=1/16, FP32 Oracle (64 KiB cols) | 435.0 | 48/5 | 77.62 | 75.16 | 76.39 | 45.30 | 94.82 | 1.00x |
| Local Hybrid K=1/16, 2-bit GPTQ (64 KiB) | 63.8 | 95/10 | 80.33 | 81.01 | 80.67 | 49.03 | 96.32 | 5.67x |
| Local Hybrid K=1/16, 2-bit RTN (64 KiB) | 63.8 | 95/10 | 52.88 | 43.74 | 48.31 | 21.15 | 79.52 | 40.18x |
| Ablation @ 64K: routing=nearest | 63.8 | 48/5 | 77.14 | 73.79 | 75.46 | 42.62 | 94.36 | 1.49x |
| Ablation @ 64K: routing=min_all | 63.8 | 48/5 | 77.76 | 76.45 | 77.10 | 47.35 | 95.58 | 1.49x |
| Ablation @ 64K: fusion=div_m | 63.8 | 48/5 | 79.20 | 78.62 | 78.91 | 49.48 | 96.60 | 1.49x |
| Ablation @ 64K: fusion=raw | 63.8 | 48/5 | 78.42 | 77.51 | 77.97 | 48.86 | 96.58 | 1.49x |
| Ablation @ 64K: means=fp16 | 63.7 | 52/3 | 78.49 | 77.57 | 78.03 | 47.35 | 96.01 | 1.64x |
| Ablation @ 64K: no shrinkage (n0=0) | 63.8 | 48/5 | 77.22 | 74.25 | 75.74 | 43.04 | 94.19 | 1.57x |
| Local Hybrid K=1/16, 2-bit GPTQ (128 KiB) | 127.1 | 180/26 | 83.18 | 84.57 | 83.87 | 53.46 | 97.10 | 3.41x |
| Local Hybrid K=1/32, 4-bit GPTQ (256 KiB) | 251.6 | 189/13 | 81.23 | 81.87 | 81.55 | 50.20 | 96.34 | 1.27x |
| Local Hybrid K=1/32, 2-bit GPTQ (256 KiB, best local) | 253.0 | 193/31 | 83.97 | 86.07 | 85.02 | 54.48 | 97.56 | 3.15x |
| Local Hybrid K=1/64, 2-bit GPTQ (256 KiB) | 250.0 | 193/13 | 82.41 | 84.99 | 83.70 | 51.88 | 97.71 | 4.83x |
| Local 784-only K=16, 4-bit GPTQ (64 KiB) | 62.3 | 0/8 | 72.77 | 66.59 | 69.68 | 38.52 | 92.77 | 1.62x |
| Local 784-only K=16, 2-bit GPTQ (64 KiB) | 62.5 | 0/16 | 79.84 | 79.82 | 79.83 | 47.99 | 96.24 | 6.64x |

- Dev-27 exhibits the exact same budget crossover as Real-IAD: global Comp-LDCT-GPTQ4 ★ leads at <= 64 KiB (84.39 vs best local 83.33), while `hyb_k32_b2_gptq_256k` (253.0 KiB) matches global 256 KiB AUPRO@5 (85.02 vs 85.13) with higher I-AUROC (97.56 vs 97.36). All 87 Dev-27 arms live in `local_subspace_lasq_dev27.csv`.

## 5. Parity checks (Dev-27 & Real-IAD) and uniform configuration audit

| Benchmark | Anchor arm | Metric | Observed | Expected | Delta (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Dev-27 (27 classes) | glob_2s_gptq4_64k | AUPRO@5 | 84.39 | 84.39 | +0.001 |
| Dev-27 (27 classes) | glob_2s_gptq4_16k | AUPRO@5 | 78.28 | 78.28 | -0.001 |
| Real-IAD (30 classes) | glob_2s_gptq4_64k | aupro_05_pct | 89.18 | 89.15 | +0.030 |
| Real-IAD (30 classes) | glob_2s_gptq4_64k | pixel_ap_pct | 40.16 | 40.14 | +0.016 |
| Real-IAD (30 classes) | glob_2s_gptq4_64k | image_auroc_pct | 87.58 | 87.56 | +0.022 |
| Real-IAD (30 classes) | glob_2s_gptq4_16k | aupro_05_pct | 81.86 | 81.90 | -0.039 |
| Real-IAD (30 classes) | glob_2s_gptq4_16k | pixel_ap_pct | 29.37 | 29.45 | -0.080 |
| Real-IAD (30 classes) | glob_2s_gptq4_16k | image_auroc_pct | 83.17 | 83.24 | -0.073 |

- All Dev-27 frontier arms and all 6 Real-IAD shards ran with the exact same uniform default configuration (`routing=top2`, `fusion_mode=fuse_eq`, `mean_mode=int8_res`, Empirical-Bayes covariance shrinkage n0=768, scale_weights=0.40/0.60), ensuring strict apples-to-apples comparability across all 57 classes.
- Note on encode latency: because `HessianCholeskyCache` caches float64 Cholesky factors across arms sharing K, cold-start offline encode time at K=32 is ~1.7 s/class (`hyb_k32_b4_gptq_128k`: 1,664.5 ms) vs 519.6 ms warm-cache for `hyb_k32_b2_gptq_256k`; load time is 11.2 ms/class.

## Notes

- Machine-readable CSVs: `local_subspace_lasq.csv` (all 35 Real-IAD arms), `local_subspace_lasq_dev27.csv` (all 87 Dev-27 arms), and `local_subspace_lasq_contrasts.csv`.
