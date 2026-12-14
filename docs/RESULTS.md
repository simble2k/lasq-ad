# Results: protocol, reading guide and caveats

Every table below is generated from `data/` by `python scripts/build_results.py`; nothing is typed by hand.
Index of tables: [results/tables/README.md](../results/tables/README.md).

## Protocol

- **Metric.** AUPRO@5 %: area under the per-region overlap curve up to a 5 % false-positive rate, i.e. how well defect regions are outlined while the clean background stays quiet. Also reported: Small-AUPRO@5 (smallest quarter of defect regions), Pixel AP, image AUROC (I-AUROC).
- **Development set Dev-27.** 15 MVTec AD + 12 VisA classes. Macro = 0.5 × MVTec AD mean + 0.5 × VisA mean, so both datasets weigh the same.
- **Bank size.** KiB = 1,024 bytes of the serialized per-class file (header included), averaged like the metric.
- **Statistics.** Paired image-cluster bootstrap, 10,000 resamples. With a ±0.50 pp margin: **WIN** = whole 95 % CI above +0.50; **LOSS** = below −0.50; **EQUIV** = inside [−0.50, +0.50]; **INCONC** = anything else. [Dev-27 contrasts](../results/tables/contrasts_dev27.md) · [holdout contrasts](../results/tables/contrasts_holdouts.md).
- **Blindness.** Settings were frozen on Dev-27. MPDD, MVTec LOCO and MVTec AD 2 were locked before evaluation (Stage 4). KolektorSDD2 was pre-registered with a lock file written before inference. The MVTec AD 2 private splits were scored by the official server.

## Story in five tables

1. **[Hypotheses H1/H2/H4](../results/tables/hypotheses_stage1.md)** (Stage 1). At full rank, Comp-INT8 is EQUIV to PCA-FP16 (84.06 vs 84.07) with 81.9 % fewer bytes. Under hard caps it WINs against PCA-INT8 at 256, 128 and 64 KiB. A rotation before INT4 (Comp-DCT2D-RTN4) WINs against plain INT4 (Comp-RTN4) by 5.43 pp at 64 KiB.
2. **[Dev-27 at 64 KiB](../results/tables/dev27_64k.md)** (Stage 8, the main comparison). Comp-LDCT-GPTQ4 reaches 83.27, the best of all banks at that size; it WINs against every PCA-side INT4 codec, RP-PCA-FP16 and the coresets. Against RP-PCA-Tight-FP16 the gap (+0.75 pp) is positive but INCONC on AUPRO; it is large on Pixel AP (56.41 vs 52.87).
3. **[Rate–quality](../results/tables/dev27_rate_quality.md)** and **[full rank](../results/tables/dev27_full_rank.md)**. The proposed INT4 codec is within 0.10 pp of the uncompressed detector at 156.12 KiB and degrades gracefully down to 16 KiB.
4. **[Ablation](../results/tables/ablation_64k.md)** and **[rotation geometry](../results/tables/rotation_64k.md)**. Left rotation and GPTQ each contribute; the left rotation is what spreads outliers.
5. **[External](../results/tables/external_64k.md)**, **[blind holdouts](../results/tables/blind_holdouts.md)**, **[MVTec AD 2 server](../results/tables/ad2_private_server.md)**. Frozen recipes transfer to new datasets.

Deployment numbers: [latency](../results/tables/latency_profile.md), [multi-SKU footprint](../results/tables/multi_sku_footprint.md). Other backbones and DINOv2 depths: [cross_backbone](../results/tables/cross_backbone.md).

## Caveats (say these out loud)

1. **MVTec AD 2 public split reverses AUPRO.** At 64 KiB, PCA-LDCT-Clip4 scores 44.86 AUPRO@5 against 40.13 for Comp-LDCT-GPTQ4, while ours keeps the higher Pixel AP (26.99 vs 21.10). The Stage 5 analysis traced this to a *detector shift*: truncating the PCA side boosts AUPRO on the many tiny (< 0.2 % of the image) regions of AD 2 while losing pixel precision; FP32 banks with the same columns reproduce the effect, so it is not a quantization error. On the hidden private splits the server scores were 56.08 (Comp-INT8, 248.90 KiB) and 54.55 (Comp-LDCT-GPTQ4, 63.97 KiB).
2. **ClassF1 on MVTec AD 2 is not used.** An audit on the public split showed the server's fixed pixel threshold flags almost every normal image as defective for both banks, so ClassF1 sits at the "flag everything" level. Only AU-PRO@0.05 and SegF1 are reported.
3. **MVTec LOCO (all):** Comp-INT8 is marginally above Comp-LDCT-GPTQ4 at 64 KiB (42.51 vs 42.28); the INT4 codec wins on the structural subset.
4. **Single scale vs two scales.** On Dev-27, Comp-LDCT-GPTQ4 with only the 784-px scale scores 83.71 at 64 KiB (INCONC vs two scales), but it loses on MPDD (85.85 vs 87.47), LOCO (40.00 vs 42.28) and KolektorSDD2 (93.14 vs 94.62), so the two-scale design is kept.
5. **INT4 numerics depend slightly on the GPU batch.** Comp-LDCT-GPTQ4 @ 64 KiB is 83.17 in the Stage 7 run (batch 4) and 83.27 in Stage 8 (batch 8). Tables use Stage 8; the Stage 7 number is in `data/dev27/stage7_dev27_per_cat.csv`. The banks themselves are byte-identical between the Stage 7 and Stage 8 encoders (checked by `tests/test_parity.py`).
6. **The complement trick is DINOv2-specific.** On WideResNet-50 the PCA side is better at 64 KiB (57.12 for PCA-LDCT-Clip4 vs 51.90); on CLIP the two are close ([table](../results/tables/cross_backbone.md)). It works when normal patches fill most of the feature space, so the complement is small.
7. **Baselines are re-implementations on the same features**, not numbers copied from their papers: PCA-FP16 is SubspaceAD adapted to two scales; Mahalanobis-LW is a global patch Gaussian (not spatial PaDiM); coresets use plain 1-NN without PatchCore's re-weighting; product quantization uses M = 32 with FP16 codebooks.
8. **Stage 7 post-lock checks were not blind** (they reused MPDD / LOCO / AD 2 after Stage 4); they are kept in `data/holdouts/` for transparency, not as evidence.

## Where each number comes from

| Table | Source files in `data/` | Run |
| :--- | :--- | :--- |
| dev27_64k, dev27_rate_quality, dev27_full_rank | `dev27/stage8_table8_dev27.csv`, `dev27/stage8c_dev27_rp_pca_tight.csv` (+ PCA-INT8 from `dev27/stage1_h1_h2.csv`) | Stage 8 / 8C / 1, NVIDIA L4 |
| hypotheses_stage1 | `dev27/stage1_*.csv`, `dev27/stage1_bootstrap_verdicts_v2_fixed.json` | Stage 1 |
| ablation_64k, rotation_64k | `mechanism/stage8_s2_mechanism_dev27.csv`, `mechanism/stage6_main_table_rotation.csv` | Stage 8, Stage 6 |
| blind_holdouts | `holdouts/stage4_*.csv`, `holdouts/stage4_blind_bootstrap_verdicts.json` | Stage 4 |
| external_64k | `external/*.csv` | Stage 8 / 8C |
| ad2_private_server | `ad2_private/*.json` | official MVTec server |
| latency_profile, multi_sku_footprint | `efficiency/*.csv` | Stage 8 / 3 |
| cross_backbone | `robustness/stage8b_*.csv`, `robustness/stage8_s2_dinov2_s14_dev27.csv` | Stage 8B |
