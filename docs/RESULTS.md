# Results: protocol, reading guide and caveats

Every table below is generated from `data/` by `python scripts/build_results.py`; nothing is typed by hand.
Index of tables: [results/tables/README.md](../results/tables/README.md).

## Protocol

- **Metric.** AUPRO@5 %: area under the per-region overlap curve up to a 5 % false-positive rate, i.e. how well defect regions are outlined while the clean background stays quiet. Also reported: Small-AUPRO@5 (smallest quarter of defect regions), Pixel AP, image AUROC (I-AUROC).
- **Development set Dev-27.** 15 MVTec AD + 12 VisA classes. Macro = 0.5 × MVTec AD mean + 0.5 × VisA mean, so both datasets weigh the same.
- **Bank size.** KiB = 1,024 bytes of the serialized per-class file (header included), averaged like the metric.
- **Statistics.** Two paired tests are used depending on the table: (i) *image-cluster bootstrap* (10,000 resamples, Stage 0–9 and 100%-train Dev-27) with a ±0.50 pp margin: **WIN** = whole 95 % CI above +0.50; **LOSS** = below −0.50; **EQUIV** = inside [−0.50, +0.50]; **INCONC** = anything else; (ii) *class-level paired bootstrap + two-sided Wilcoxon signed-rank with Holm correction* (Real-IAD and post-hoc follow-ups): **EQUIV** = 95 % CI inside [−0.50, +0.50]; otherwise **WIN** / **LOSS** = Holm-adjusted p < 0.05 with 95 % CI excluding 0; else **INCONC**. [Dev-27 contrasts](../results/tables/contrasts_dev27.md) · [holdout contrasts](../results/tables/contrasts_holdouts.md).
- **Blindness.** Settings were frozen on Dev-27. MPDD, MVTec LOCO and MVTec AD 2 were locked before evaluation (Stage 4). KolektorSDD2 was pre-registered with a lock file written before inference. The MVTec AD 2 private splits were scored by the official server.

## Story in five tables

1. **[Hypotheses H1/H2/H4](../results/tables/hypotheses_stage1.md)** (Stage 1). At full rank, Comp-INT8 is EQUIV to PCA-FP16 (84.06 vs 84.07) with 81.9 % fewer bytes. Under hard caps it WINs against PCA-INT8 at 256, 128 and 64 KiB. A rotation before INT4 (Comp-DCT2D-RTN4) WINs against plain INT4 (Comp-RTN4) by 5.43 pp at 64 KiB.
2. **[Dev-27 at 64 KiB](../results/tables/dev27_64k.md)** (Stage 8, the main comparison). Comp-LDCT-GPTQ4 reaches 83.27, the highest mean of all banks at that size; it WINs against every PCA-side INT4 codec, RP-PCA-FP16 and the coresets. Against RP-PCA-Tight-FP16 the gap (+0.75 pp) is positive but INCONC on AUPRO; it is large on Pixel AP (56.41 vs 52.87).
3. **[Rate–quality](../results/tables/dev27_rate_quality.md)** and **[full rank](../results/tables/dev27_full_rank.md)**. The proposed INT4 codec is within 0.10 pp of the uncompressed detector at 156.12 KiB and degrades gracefully down to 16 KiB.
4. **[Ablation](../results/tables/ablation_64k.md)** and **[rotation geometry](../results/tables/rotation_64k.md)**. Left rotation and GPTQ each contribute; the left rotation is what spreads outliers.
5. **[External](../results/tables/external_64k.md)**, **[blind holdouts](../results/tables/blind_holdouts.md)**, **[MVTec AD 2 server](../results/tables/ad2_private_server.md)**. Frozen recipes transfer to new datasets.

Deployment numbers: [latency](../results/tables/latency_profile.md), [single-device Tesla T4 latency & VRAM](../results/tables/latency_vram_same_gpu.md), [multi-SKU footprint](../results/tables/multi_sku_footprint.md). Other backbones and DINOv2 depths: [cross_backbone](../results/tables/cross_backbone.md).

## Ablations, mechanism and robustness

The index [ablations.md](../results/tables/ablations.md) lists one question per row with its short answer and table. The ones most likely to come up:

- **Design choices.**
  - [Rotation × quantizer](../results/tables/ablation_64k.md) and the [Stage 7 promotion gates](../results/tables/encoder_selection_gates.md): why left DCT + GPTQ.
  - [Truncation side](../results/tables/truncation_side.md): why the complement, already true in FP32.
  - [Head-free pipeline](../results/tables/head_free_pipeline.md): a K-means context head lifts AUPRO@5 from 83.66 to 84.30 but needs 288.83 KiB instead of 156.12.
  - [Byte split and column choice](../results/tables/column_allocation.md).
- **Sensitivity.** [Hyper-parameters](../results/tables/hyperparameter_sensitivity.md):
  - GPTQ damping γ from 0 to 1 keeps AUPRO@5 between 83.18 and 83.34.
  - Row order and image-score top-k barely matter.
  - A wide Gaussian blur (k = 25) drops AUPRO@5 from 83.27 to 80.87.
  - τ below 0.98 changes the stored side (see the caveat below).
- **Mechanism.**
  - [QR on/off](../results/tables/qr_ablation.md).
  - [Post-QR leakage and the M3 bound](../results/tables/postqr_leakage_m3.md): the bound holds in every case.
  - [MVTec AD 2 reversal by defect size](../results/tables/ad2_mechanism.md) and [fidelity to the full detector](../results/tables/fidelity_to_full_detector.md).
- **Robustness.**
  - [Few build images](../results/tables/robustness_nbuild.md).
  - [Full-frame MVTec AD](../results/tables/mvtec_fullframe.md): the center crop removes 14 of 1,891 defect regions, and the ranking is unchanged.
  - [Class-level statistics](../results/tables/class_level_stats.md): BCa intervals, sign-flip p-values, wins/ties/losses per class.

## 100% official train split (full-frame, 256×256)

To align the benchmark and ablation studies with the 100% official train split (3,629 MVTec AD + 8,659 VisA normal images, full-frame bicubic resizing, evaluated at 256×256 on Tesla T4), the complete 100%-train track (92 Kaggle arms + 17 paired image-cluster bootstrap / class-level BCa contrasts + companion Drive sensitivity and cross-backbone runs + post-hoc bit-width/rotation sweep) is stored under `data/benchmark_100pct/` and kept strictly separate from the Stage 0–9 (80% build split) tables above.

- **[Consolidated 100%-train results](../results/tables/benchmark_100pct_results.md):** At 64 KiB, Comp-LDCT-GPTQ4 reaches 84.39 AUPRO@5 (55.07 Pixel AP, 97.36 I-AUROC), WINning against Comp-INT8 (82.54), PCA-LDCT-GPTQ4 (81.87), Comp-LDCT-RTN4 (83.72), and Comp-RTN4 (78.12), while staying EQUIV to its unquantized FP32 same-column oracle (84.41). Against RP-PCA-Tight-FP16 at 64 KiB (83.72 AUPRO@5, 51.79 Pixel AP), the gap is +0.67 pp (INCONC on AUPRO@5, +3.28 pp Pixel AP, 17/6/4 classes W/T/L). At full rank, Comp-LDCT-GPTQ4 (158.90 KiB, 10.6× smaller) and Comp-INT8 (313.32 KiB) are both EQUIV to uncompressed PCA-FP16 (1,689.80 KiB, 85.13 AUPRO@5). Across backbones, DINOv2-S/14 fits its full complement in 36.76 KiB (82.63 vs 82.73 PCA-FP16), whereas CLIP ViT-B/16 (66.09 vs 64.76) and WideResNet-50 (54.31 vs 52.77) prefer the PCA side at 64 KiB.
- **[Consolidated 100%-train ablations](../results/tables/benchmark_100pct_ablations.md):** Covers the rotation × quantizer and GPTQ Hessian matrix (Theorem M3 bound holds in 1,458/1,458 cases; setting Hessian = I or diag drops 64 KiB from 84.39 to 83.72), input resolution sweep (392+784 at 84.39 beats 392+518 at 82.71, WIN), DINOv2 block depth (5–8 beats early 1–4 at 69.77, WIN, and late 8–11 at 83.51, while 5–9 reach 85.30), fusion / blur / top-k / byte split, and hyper-parameter sensitivity (τ ≥ 0.98 stable at 84.35–84.40; no-QR 84.39; γ ∈ [0, 1] in 84.26–84.34).
- **[Bit-width (2/3/4-bit) & orthogonal rotation ablations](../results/tables/bits_rotations_dev27.md):** At 64 KiB, 4-bit GPTQ (84.39) is EQUIV to 3-bit GPTQ (84.38), Block-Hadamard-256 (84.38), and 3-seed Haar random orthogonal matrices (84.32 ± 0.07) while preserving byte alignment and keeping spectral rounding error below 1 on 27/27 classes; at 16 KiB, 3-bit (79.80) and 2-bit (80.80) GPTQ trade higher normal-energy leakage for extra columns.
- **[Real-IAD paired GPTQ4 vs. RTN4 vs. FP32 oracle](../results/tables/realiad_gptq4_vs_rtn4.md):** Post-hoc 30-class Real-IAD check confirms that at 64 KiB Comp-LDCT-GPTQ4 (89.15) is EQUIV to its 80-column FP32 oracle (89.24) and cuts 85% of excess normal energy over Comp-LDCT-RTN4 (88.76, +0.39 pp, INCONC); at 16 KiB it WINs by +8.00 pp (81.90 vs 73.89, 29/30 classes).
- **[Unified Tesla T4 systems & offline build benchmark](../results/tables/systems_benchmark_t4.md):** Profiles all five DINOv2-B codecs in one T4 run—showing load-time QR costs 0.96 ms (2.76 vs 1.80 ms) while RP-PCA-Tight-FP16 switches 20× slower (55.25 ms) with 3.8× larger decoded VRAM—and separates offline build cost into streaming extraction (15.85–105.14 s) vs. pure codec encoding (870.98 ms for Comp-LDCT-GPTQ4, 2,154.18 ms for RP-PCA-Tight-FP16).
- **[GPTQ optimality, stronger RTN, 16 KiB oracle mechanism & low-N stability](../results/tables/gptq_optimality_dev27.md):** At 16 KiB (4-bit), 1-pass GPTQ (78.28) WINs against 56-grid MSE-clip RTN (73.16), diag(H)-weighted clip RTN (73.17), asymmetric min-max RTN (72.14), and byte-matched group-64 RTN (72.59) by +4.85 to +8.05 pp (24–26/27 classes, Holm p < 0.0001), and beats all five RTN baselines by +1.85 to +5.15 pp at 64 KiB (3-bit). It is EQUIV to 10-pass coordinate descent (78.37 at 16 KiB 4-bit; 84.35 at 64 KiB 3-bit; 83.95 at 64 KiB 2-bit), EQUIV to the exact projected Hessian at 64 KiB (84.41 vs 84.39), explains the 16 KiB oracle-surpass effect (+0.71 pp paired WIN over contiguous oracle 77.51 via mild mixing into dropped complement directions, compared with strided oracle 81.43), completes the 16 KiB RTN bit-width controls (3-bit RTN 56.94; 2-bit RTN 46.44), and matches the 64 KiB FP32 oracle down to N = 10 build images (83.13 vs 83.12).
- **[CPU latency, 1,000-SKU catalog scaling & CPU offline encode cost](../results/tables/systems_cpu_multisku.md):** On 4 CPU threads, Comp-LDCT-GPTQ4 switches in 9.59 ms and scores in 7.55 ms (4.8× and 4.9× faster than PCA-FP16 at 46.18 / 36.94 ms), while DINOv2-B/14 and DINOv2-S/14 forward passes take 4,633.0 ms and 1,673.9 ms. Across 1,000 distinct SKUs, serialized storage is 62.47 MiB vs. 1,526.89 MiB for PCA-FP16 (24.4× smaller), rapid 200-class switching reaches 54.1 sw/s on CPU-4T and 218.0 sw/s on Tesla T4 (11.9× faster than RP-PCA-Tight-FP16 at 18.3 sw/s), and 1-pass CPU-4T encoding takes 366.46 ms at 64 KiB vs. 1,228.89 ms for 10-pass CD and 2,070.86 ms for RP-PCA-Tight-FP16.
- **[Real-IAD follow-up: DINOv2-S/14, DINOv2-B/14 & DINOv2-G/14 controls](../results/tables/realiad_followup.md):** Across all 30 Real-IAD classes (750 rows across Tracks 1–3), DINOv2-S/14 fits its full complement in 36.2 KiB (87.86 AUPRO@5, EQUIV to PCA-FP16 at 87.99 and 443.4 KiB; break-even drops to 34 classes vs. STFPM-MNV2, 158 vs. PatchCore-Lite, and 615 vs. PaDiM-Lite), and beats peak RTN4 by +0.86 pp at 16 KiB (86.15 vs. 85.29, WIN, 23/30 classes). On DINOv2-B/14 at 16 KiB (4-bit), GPTQ (81.90) WINs against peak (73.89, +8.00 pp), 56-grid MSE-clip (76.32, +5.58 pp), diag(H)-weighted clip (76.70, +5.20 pp), and group-64 RTN (76.16, +5.74 pp) on 29–30/30 classes, beats 3-bit/2-bit peak RTN by +25.99/+33.71 pp (84.03 vs. 58.04; 85.58 vs. 51.87), and at 64 KiB 3-bit GPTQ (89.34) is EQUIV to 4-bit GPTQ (89.15) and 2-bit GPTQ (88.83, INCONC vs. 4-bit, +13.61 pp vs. peak RTN 75.22). On DINOv2-G/14 at 64 KiB (single-scale 672 px, 80 cols), GPTQ (90.17, ratio 1.24x) WINs over peak RTN4 (88.59, ratio 3.06x) by +1.58 pp (28/30 classes, Holm p < 0.0001) and is EQUIV to its 80-column FP32 oracle (90.25, -0.08 pp), while peak RTN4 loses -1.66 pp vs. the oracle (LOSS, 4/30).
- **[Dev-27 DINOv2-S/14 16 KiB & full-complement follow-up](../results/tables/dinov2s_16k_dev27.md):** On Dev-27 (100% train), DINOv2-S/14 fits its full complement in 36.8 KiB (82.62 AUPRO@5, EQUIV to PCA-FP16 at 82.74 and 441.0 KiB, -0.11 pp, identical 51.58 Pixel AP). At 16 KiB (15.8 KiB, 36 cols/scale), Comp-LDCT-GPTQ4 reaches 80.97 AUPRO@5 vs. 80.43 for peak RTN4 (+0.58 pp, 19/27 classes, INCONC after Holm) and is EQUIV to its 16 KiB FP32 oracle (81.20, -0.21 pp).
- **[Unified single-run T4 GPU & CPU-4T systems benchmark](../results/tables/systems_unified_table8.md):** Profiles all 9 DINOv2-B/S/G configurations in one consecutive T4 + CPU-4T run with zero blank cells: Comp-LDCT-GPTQ4 @ 64 KiB runs in 54.86 ms on T4 (4.36 ms switch with QR, 1.72 ms without QR, 1.25 ms score, 232.0 MiB peak VRAM) and 8.54 / 6.49 ms switch / score on CPU-4T; DINOv2-S runs in 25.78 ms on T4 (88.8 MiB); DINOv2-G runs in 267.20–276.31 ms (1,754.7–1,760.4 MiB); standalone CPU-4T FP32 forwards take 3,959.0 ms (DINOv2-B) and 1,487.3 ms (DINOv2-S). Isolated torch-free child-process 1,000-SKU host RSS Delta tracks serialized storage at 1.00x (+62.71 MiB vs. +1,531.50 MiB for PCA-FP16), switching at 62.4 sw/s (CPU-4T) and 225.2 sw/s (T4), and end-to-end CPU-4T encode from covariance takes 466.33 ms vs. 1,913.63 ms for RP-PCA-Tight-FP16.
- **[Local-Subspace LASQ-AD across Dev-27 & Real-IAD (16–256 KiB)](../results/tables/local_subspace_lasq.md):** Post-hoc 57-class study (Dev-27: 87 arms × 27 classes = 2,349 rows; Real-IAD: 35 arms × 30 classes = 1,050 rows) testing compressed local subspaces under `top2` routing, `fuse_eq` fusion, `int8_res` centroids, and Empirical-Bayes shrinkage ($n_0=768$). At $\le 64$ KiB, global Comp-LDCT-GPTQ4 remains superior (Real-IAD 89.18 vs. best local 87.70, −1.48 pp LOSS) due to $K$-way column starvation rather than quantization error (64 KiB local 4-bit GPTQ 80.51 matches its FP32 oracle 80.53 and beats RTN by +8.63 / +34.05 / +49.58 pp across 4-bit 64 KiB, 2-bit 64 KiB, and 2-bit 16 KiB). At 256 KiB, 2-bit Hybrid Local ($K=1/32$, 252.8 KiB, 303× smaller than LocalSubspaceAD-B) reaches 90.02 AUPRO@5, 44.24 Pixel AP (+6.93 pp WIN vs. LocalSubspaceAD-B 37.30), and 89.20 I-AUROC (+1.41 pp WIN vs. global 256 KiB 87.78 on 25/30 classes; +1.33 pp Multi-Part AUPRO@5 on 6/7 classes and +3.62 pp Multi-Part I-AUROC on 7/7 classes without collapsing on smooth classes at 88.15 vs. 77.71), operating empirically outside Proposition 1's $\|\Delta\|_2 < 1$ bound.

## Stage 9: is there room for a better 4-bit quantizer?

Stage 9 compares Comp-LDCT-GPTQ4 with an oracle that keeps the **same complement columns without quantization** ([table](../results/tables/stage9_ceiling.md), [figure](../results/figures/fig5_quantization_headroom.png)). The gap is −0.254 / +0.184 / +0.145 / +0.097 pp at 16 / 32 / 64 / 128 KiB. Any better 4-bit quantizer could gain at most that much. The accuracy lost at small budgets comes from keeping fewer columns, not from 4-bit rounding.

On the 8 hardest classes ([pilot](../results/tables/stage9_pilot.md)), two alternatives were tried:
- **Comp-LDCT-DPLO4** directly optimises the post-QR leakage. At 64 KiB it scores 83.29 against 83.26 for Comp-LDCT-GPTQ4 on the same classes, for about 12 s of extra encoding per class.
- **Comp-LDCT-ProjGPTQ4** (a projected Hessian) is free and best on the pilot: 74.74 / 81.43 / 83.40 at 16 / 32 / 64 KiB.

Both are mechanism studies only. They were not run on all classes or on any holdout, so neither replaces the proposed model.

## Caveats (say these out loud)

1. **MVTec AD 2 public split reverses AUPRO.** At 64 KiB, PCA-LDCT-Clip4 scores 44.86 AUPRO@5 against 40.13 for Comp-LDCT-GPTQ4, while ours keeps the higher Pixel AP (26.99 vs 21.10). The Stage 5 analysis traced this to a *detector shift*: truncating the PCA side boosts AUPRO on the many tiny (< 0.2 % of the image) regions of AD 2 while losing pixel precision; FP32 banks with the same columns reproduce the effect, so it is not a quantization error. On the hidden private splits the server scores were 56.08 (Comp-INT8, 248.90 KiB) and 54.55 (Comp-LDCT-GPTQ4, 63.97 KiB).
2. **ClassF1 on MVTec AD 2 is not used.** An audit on the public split showed the server's fixed pixel threshold flags almost every normal image as defective for both banks, so ClassF1 sits at the "flag everything" level. Only AU-PRO@0.05 and SegF1 are reported.
3. **MVTec LOCO (all):** Comp-INT8 is marginally above Comp-LDCT-GPTQ4 at 64 KiB (42.51 vs 42.28); the INT4 codec wins on the structural subset.
4. **Single scale vs two scales.** On Dev-27, Comp-LDCT-GPTQ4 with only the 784-px scale scores 83.71 at 64 KiB (INCONC vs two scales), but it loses on MPDD (85.85 vs 87.47), LOCO (40.00 vs 42.28) and KolektorSDD2 (93.14 vs 94.62), so the two-scale design is kept.
5. **INT4 numerics depend slightly on the GPU batch.** Comp-LDCT-GPTQ4 @ 64 KiB is 83.17 in the Stage 7 run (batch 4) and 83.27 in Stage 8 (batch 8). Tables use Stage 8; the Stage 7 number is in `data/dev27/stage7_dev27_per_cat.csv`. The banks themselves are byte-identical between the Stage 7 and Stage 8 encoders (checked by `tests/test_parity.py`).
6. **The complement trick is DINOv2-specific.** On WideResNet-50 the PCA side is better at 64 KiB (57.12 for PCA-LDCT-Clip4 vs 51.90); on CLIP the two are close ([table](../results/tables/cross_backbone.md)). It works when normal patches fill most of the feature space, so the complement is small.
7. **Baselines are re-implementations on the same features**, not numbers copied from their papers: PCA-FP16 is SubspaceAD adapted to two scales; Mahalanobis-LW is a global patch Gaussian (not spatial PaDiM); coresets use plain 1-NN without PatchCore's re-weighting; product quantization uses M = 32 with FP16 codebooks.
8. **Stage 7 post-lock checks were not blind.** They reused MPDD / LOCO / AD 2 after Stage 4. They are shown in [postlock_stage7](../results/tables/postlock_stage7.md) for transparency, not as evidence.
9. **DINOv2 blocks 5–8 are not the best choice on Dev-27.** Blocks 5–9 lift every codec by 0.7–1.4 pp ([table](../results/tables/blocks_5_8_vs_5_9.md)). Blocks 5–8 were fixed by the protocol before the blind sets, so switching now would make the holdout results post hoc. The ranking of the codecs is the same with either choice.
10. **τ must stay at or above 0.98.** For τ ≤ 0.95 the PCA subspace is smaller than its complement, so the adaptive rule stores the PCA side and accuracy falls to the PCA-side level. These rows are named `Adapt-*` in [hyperparameter_sensitivity](../results/tables/hyperparameter_sensitivity.md).
11. **Stage 9 numbers come from the team Drive, not from the original Git repository.** No SHA-256 manifest exists for them; this repository records their Drive IDs, sizes and hashes ([PROVENANCE](PROVENANCE.md)). Stage 9 is a separate run, so its Comp-LDCT-GPTQ4 values differ from Table 8 by < 0.1 pp (83.21 vs 83.27 at 64 KiB).

## Where each number comes from

| Table | Source files in `data/` | Run |
| :--- | :--- | :--- |
| dev27_64k, dev27_rate_quality, dev27_full_rank | `dev27/stage8_table8_dev27.csv`, `dev27/stage8c_dev27_rp_pca_tight.csv` (+ PCA-INT8 from `dev27/stage1_h1_h2.csv`) | Stage 8 / 8C / 1, NVIDIA L4 |
| hypotheses_stage1 | `dev27/stage1_*.csv`, `dev27/stage1_bootstrap_verdicts_v2_fixed.json` | Stage 1 |
| ablation_64k, rotation_64k | `mechanism/stage8_s2_mechanism_dev27.csv`, `mechanism/stage6_main_table_rotation.csv` | Stage 8, Stage 6 |
| blind_holdouts | `holdouts/stage4_*.csv`, `holdouts/stage4_blind_bootstrap_verdicts.json` | Stage 4 |
| external_64k | `external/*.csv` | Stage 8 / 8C |
| ad2_private_server | `ad2_private/*.json` | official MVTec server |
| latency_profile, latency_vram_same_gpu, multi_sku_footprint | `efficiency/*.csv` | Stage 8 / 3 + Kaggle Tesla T4 |
| cross_backbone | `robustness/stage8b_*.csv`, `robustness/stage8_s2_dinov2_s14_dev27.csv` | Stage 8B |
| head_free_pipeline, blocks_5_8_vs_5_9 | `ablation/stage2_*.csv` | Stage 2 |
| hyperparameter_sensitivity | `ablation/stage8_{gamma,actorder,tau,micro,res392_518}*.csv` | Stage 8 |
| column_allocation, truncation_side, int4_side_full_rank | `ablation/stage6_*`, `mechanism/stage6_*` | Stage 6 |
| qr_ablation, ad2_mechanism, fidelity_to_full_detector | `mechanism/posthoc_*` | Stage 5 |
| postqr_leakage_m3, encoder_selection_gates, class_level_stats | `mechanism/stage8_postqr_leakage_dev27.csv`, `dev27/stage7_dev27_decision.json`, `dev27/stage8*_class_stats.json` | Stage 8 / 8C / 7 |
| robustness_nbuild, mvtec_fullframe | `robustness/stage3_nbuild.csv`, `robustness/stage8_nbuild_s2_dev27.csv`, `external/mvtec_*` | Stage 3 / 8 / 9 |
| stage9_ceiling, stage9_pilot, stage9_cross_family | `stage9/*` (team Drive) | Stage 9 |
| benchmark_100pct_results, benchmark_100pct_ablations | `benchmark_100pct/ablation_100pct_*_detailed.csv`, `benchmark_100pct/{bootstrap_dev27,stats_class_level}_100pct.csv`, `benchmark_100pct/extra_ablation_*.csv` | 100% train, full-frame, Tesla T4 (Kaggle + Drive) |
| sota_lowmem_comparison | `sota_lowmem/sota_lowmem_{per_class,ablation_per_class}.csv` | Low-memory SOTA harness, Tesla T4 / NVIDIA L4 (Kaggle) |
| sota_lowmem_realiad_extra | `sota_lowmem/sota_lowmem_{seeds_per_class,realiad_extra_per_class}.csv` | Low-memory SOTA harness + `realiad_extra` add-on, Tesla T4 (Kaggle) |
| subspacead_g_compression | `subspacead_g/subspacead_g_{realiad_per_class,dev27_per_class,dev27_contrasts}.csv` | DINOv2-G/14 672 px compression, Tesla T4 (Colab + Kaggle) |
| bits_rotations_dev27 | `benchmark_100pct/bits_rotations_dev27_{per_class.csv,summary.json}` | Post-hoc 2/3/4-bit & rotation sweep, Dev-27, Tesla T4×2 (Kaggle) |
| realiad_gptq4_vs_rtn4 | `sota_lowmem/realiad_gptq4_vs_rtn4_{per_class.csv,summary.json}` | Post-hoc Real-IAD 30-class GPTQ4 vs. RTN4 @ 64 & 16 KiB, Tesla T4×2 (Kaggle) |
| systems_benchmark_t4 | `efficiency/systems_benchmark_t4.json` | Unified DINOv2-B latency, decoded VRAM & offline build, Tesla T4 (Kaggle) |
| gptq_optimality_dev27 | `benchmark_100pct/gptq_optimality_dev27_{per_class.csv,summary.json}` | Post-hoc stronger RTN, 10-pass CD, projected Hessian, 16 KiB oracle mechanism & low-N stability, Dev-27, Tesla T4×2 (Kaggle) |
| systems_cpu_multisku | `efficiency/systems_cpu_multisku.json` | CPU 1T/4T latency, 1,000-SKU catalog scaling & CPU-4T offline encode cost, x86_64 + Tesla T4 (Kaggle) |
| realiad_followup | `sota_lowmem/realiad_followup_{per_class.csv,summary.json}`, `sota_lowmem/realiad_followup_vitg_{per_class.csv,summary.json}` | Post-hoc Real-IAD 30-class DINOv2-S/14, DINOv2-B/14 & DINOv2-G/14 follow-up, Tesla T4×2 (Kaggle) |
| dinov2s_16k_dev27 | `benchmark_100pct/dinov2s_16k_dev27_{per_class.csv,summary.json}` | Post-hoc Dev-27 100%-train DINOv2-S/14 16 KiB & full-complement follow-up, Tesla T4×2 (Kaggle) |
| systems_unified_table8 | `efficiency/systems_unified_table8.json` | Unified single-run T4 GPU + CPU-4T latency/VRAM across DINOv2-B/S/G, isolated 1,000-SKU RSS & CPU-4T encode (Kaggle) |
| local_subspace_lasq | `benchmark_100pct/local_subspace_dev27_{per_class.csv,summary.json}`, `sota_lowmem/local_subspace_realiad_{per_class.csv,summary.json}` | Post-hoc Local-Subspace LASQ-AD (16–256 KiB, 4/3/2-bit) on Dev-27 (87 arms, Kaggle T4×2) & Real-IAD (30 classes × 35 arms, 5 Colab T4 + 1 Kaggle T4×2) |
