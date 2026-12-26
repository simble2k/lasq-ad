# Raw result files

Experiment result files (130 total): 83 byte-identical files from the original repository, 7 Stage 9 files from the team Drive, 18 files from the 100%-train full-frame track (2 Drive CSVs from `SC203_EXTRA_ABLATION_100PCT` + 6 Kaggle Tesla T4 files from `sc203_100pct_ablation` + 2 bonus budget CSVs + 2 bit-width/rotation follow-up files + 2 GPTQ optimality / stronger RTN / oracle-mechanism / low-N follow-up files + 2 DINOv2-S/14 16 KiB Dev-27 follow-up files + 2 Local-Subspace LASQ-AD Dev-27 files), 13 exported summary files from the low-memory SOTA benchmark harness and Real-IAD follow-ups (`sota_lowmem/`, including the 30-class Local-Subspace LASQ-AD study), 4 files from the 57-class SubspaceAD-G compression study (`subspacead_g/`), and 5 single-device Tesla T4 & CPU/1,000-SKU latency/VRAM/build files (`efficiency/latency_vram_*`, `efficiency/systems_benchmark_t4.json`, `efficiency/systems_cpu_multisku.json`, and `efficiency/systems_unified_table8.json`; SHA-256 in [`MANIFEST.csv`](MANIFEST.csv), origin in [docs/PROVENANCE.md](../docs/PROVENANCE.md)). They keep their **original file names and original method labels**; translate labels with `lasq_ad.naming.parse_legacy` or read the renamed versions in [`results/`](../results/tables/README.md).

| Folder | Contents | Main files |
| :--- | :--- | :--- |
| `dev27/` | Development set (15 MVTec AD + 12 VisA classes): main comparison, hypotheses, encoder selection | `stage8_table8_dev27.csv` (Table 8, 29 methods x budgets), `stage8c_dev27_rp_pca_tight.csv`, `stage1_h1_h2.csv`, `stage1_h4_codecs.csv`, `stage7_dev27_per_cat.csv`, bootstrap JSONs |
| `mechanism/` | Why it works: rotation geometry, quantizer factorial, QR ablation, MVTec AD 2 detector shift | `stage6_*`, `stage8_s2_mechanism_dev27.csv`, `stage8_postqr_leakage_dev27.csv`, `posthoc_*` |
| `holdouts/` | Stage 4 blind sets (MPDD, MVTec LOCO, MVTec AD 2 public, BTAD) and Stage 7 post-lock checks | `stage4_*.csv`, `stage4_blind_bootstrap_verdicts.json`, `stage7_postlock_*` |
| `external/` | Frozen Table 8 recipes on MPDD / LOCO / AD 2, pre-registered KolektorSDD2, MVTec AD full-frame | `stage8_external_frozen_table8.csv`, `stage8c_external_patch.csv`, `kolektorsdd2_*` |
| `ad2_private/` | Official MVTec AD 2 server results (hidden splits) and the ClassF1 audit | `*_leaderboard_*.json`, `mvtec_ad2_private_leaderboard_comparison.csv` |
| `efficiency/` | Load / scoring latency (L4 GPU, CPU), single-device Tesla T4 end-to-end latency, decoded VRAM, offline build cost, CPU 1T/4T & 1,000-SKU scaling, multi-SKU memory, lossless coding | `stage3_l4_profile.csv`, `stage8_multiclass_gpu_cpu_profile.csv`, `latency_vram_same_gpu.csv`, `systems_benchmark_t4.json`, `systems_cpu_multisku.json`, `stage8_multi_sku_footprint.csv` |
| `robustness/` | Other backbones (WRN50, CLIP, DINOv2-S/14), DINOv2 depth, number of build images | `stage8b_*`, `stage3_s14.csv`, `stage3_nbuild.csv` |
| `ablation/` | Design and sensitivity ablations: head-free pipeline, DINOv2 blocks 5-9, GPTQ damping / row order, tau, post-processing, input sizes, byte split between scales | `stage2_v3_ablation_M0_M5.csv`, `stage2_dev_blocks5to9_matched.csv`, `stage8_{gamma,actorder,tau,micro,res392_518}*.csv`, `stage6_m3_allocation_per_cat.csv` |
| `stage9/` | Stage 9 quantization ceiling, Pilot-8 optimiser ablation, cross-family and low-N stress test (from the team Drive, see PROVENANCE) | `stage9_0_ceiling_dev27.csv`, `stage9b_pilot_summary.csv`, `stage9c_*.csv` |
| `benchmark_100pct/` | 100% official train split, full-frame benchmark track (strictly separated from the Stage 0-9 80% build split): full 92-arm Kaggle ablation/baseline/bootstrap suite, Drive sensitivity and cross-backbone ablations, post-hoc 2/3/4-bit & orthogonal rotation sweep, GPTQ optimality / stronger RTN / oracle-mechanism / low-N study, DINOv2-S/14 16 KiB follow-up, and 87-arm Local-Subspace LASQ-AD sweep on Dev-27 | `ablation_100pct_{mvtec_ad,visa}_detailed.csv`, `rppca_16_32_dev27_per_class.csv`, `rtn4_32_128_dev27_per_class.csv`, `bits_rotations_dev27_per_class.csv`, `gptq_optimality_dev27_per_class.csv`, `dinov2s_16k_dev27_per_class.csv`, `local_subspace_dev27_per_class.csv`, `bootstrap_dev27_100pct.csv`, `extra_ablation_{mvtec_ad,visa}.csv` |
| `sota_lowmem/` | Low-memory SOTA comparison exported from the team benchmark harness: per-class results on Real-IAD (30 classes), MVTec AD (15), and VisA (12), 27-class ablation, 30-class Real-IAD seeds 1-2 & same-feature compression follow-ups, paired 64/16 KiB GPTQ4 vs. RTN4 vs. FP32 oracle ablation, DINOv2-S/14, DINOv2-B/14 & DINOv2-G/14 follow-ups, plus 35-arm Local-Subspace LASQ-AD study | `sota_lowmem_per_class.csv`, `sota_lowmem_ablation_per_class.csv`, `sota_lowmem_seeds_per_class.csv`, `sota_lowmem_realiad_extra_per_class.csv`, `realiad_gptq4_vs_rtn4_per_class.csv`, `realiad_followup_per_class.csv`, `realiad_followup_vitg_per_class.csv`, `local_subspace_realiad_per_class.csv`, `sota_lowmem_run_metadata.json` |
| `subspacead_g/` | Compressing SubspaceAD-G (DINOv2-G/14, 672 px, blocks 22-28) across all 57 classes: Real-IAD (30/30) and Dev-27 (15 MVTec AD + 12 VisA) plus Dev-27 paired bootstrap contrasts | `subspacead_g_realiad_per_class.csv`, `subspacead_g_dev27_per_class.csv`, `subspacead_g_dev27_contrasts.csv`, `subspacead_g_run_metadata.json` |
| `protocol/` | Frozen protocol, pre-evaluation lock manifests, MVTec AD 2 submission checksums | `protocol_v3.json`, `stage4_lock_manifest.json`, `stage7_lock_v2_manifest.json`, `stage8_blind_lock_manifest.json` |

## Common columns

| Column | Meaning |
| :--- | :--- |
| `dataset`, `category`, `subset` | dataset (`mvtec_ad`, `visa`, `mpdd`, `mvtec_loco`, `mvtec_ad2`, `btad`, `kolektorsdd2`), class, LOCO subset (`structural` / `logical` / `all`) |
| `arm` / `model` / `tag` / `variant` | original method label (see [NAMING.md](../NAMING.md)) |
| `budget` / `budget_kib` | per-class byte cap (`64k` = 64 KiB; `full` = full rank; `floor_*` = fixed-size floor) |
| `raw_bytes`, `raw_kib` | exact size of the serialized bank |
| `aupro_05_pct`, `aupro_30_pct` | AUPRO at 5 % / 30 % false-positive rate, in % |
| `small_aupro_05_pct` | AUPRO@5 on the smallest quarter of defect regions |
| `pixel_ap_pct`, `pixel_auroc_pct`, `image_auroc_pct` | pixel average precision, pixel AUROC, image AUROC (%) |
| `cols_392`, `cols_784` | stored columns at the 392-px and 784-px input scales |
| `ci95_low_pp`, `ci95_high_pp`, `verdict_050*` | bootstrap interval of a paired difference (percentage points) and the ±0.50 pp verdict |
