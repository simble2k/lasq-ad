# Provenance

## Source

- Repository: [`baoduong2342007/sc203-subspace-compression`](https://github.com/baoduong2342007/sc203-subspace-compression), commit `83e9a29cca2013c86443b12bdd2ee5ac2d2b787d` (branch `main`, "Add 3-tier SC203-* model registry …").
- Full experiment archive (caches, MVTec AD 2 submission tarballs, figures, Colab bundles): Google Drive folder `SC203_FINAL_MODEL` (<https://drive.google.com/drive/folders/1cpKJ78CwmpLPKRYYzScuE_r3V0bmqAvN>), access managed by the team.
- Stage 0–9 outputs were extracted from that commit; later tracks (100%-train full-frame and low-memory SOTA comparison) are documented under **Data** below.

## Code (`sc203/`)

Every function was copied from the original package with its body unchanged; only module layout, public names and docstrings changed. Each module docstring lists its source functions. The main ones:

| Here | Original |
| :--- | :--- |
| `pca.fit_pca_spectrum`, `pca.select_basis` | `sc203_bplus/subspace_codec.py` |
| `pca.make_spectrum_for_tau` | `sc203_bplus/stage8_mechanisms.py` |
| `pca.compute_build_cov_f64` | `sc203_bplus/runners/stage7_v3_optim.py` |
| `quantizers.quantize_int4_columns` (+ Hessian / clip helpers) | `sc203_bplus/stage8_mechanisms.py: quantize_s2_gptq_generalized` |
| `bank.encode_class_bank`, `bank.load_class_bank` | `sc203_bplus/subspace_codec.py` |
| `bank.encode_int4_bank` | `sc203_bplus/stage8_mechanisms.py: encode_stage8_subspace_bank` |
| `scoring.*` | `sc203_bplus/subspace_codec.py` |
| `features.extract_tokens` (+ `extract_wrn50_tokens`, `extract_clip_vit_tokens`) | `sc203_bplus/features.py`, `sc203_bplus/runners/stage8_cross_family.py` |
| `metrics.*` (AUPRO, pixel AP/AUROC, paired bootstrap) | `sc203_bplus/metrics.py` (whole file, verbatim) |
| `stats.stratified_class_level_inference`, `stats.holm_bonferroni_adjust` | `sc203_bplus/stage8_mechanisms.py`, `sc203_bplus/runners/stage8_cross_family.py` (verbatim) |

Not carried over:
- the Stage 0–9 GPU runners and Colab notebooks
- the same-feature baselines (`stage8_baselines.py`) and the Stage 9 optimisers (`stage9_dplo.py`)
- dataset loaders, Drive checkpointing and runtime lock guards

The results of these are in `data/`; [NAMING.md](../NAMING.md) marks each method as `yes` (code here) or `results only`.

**Metric parity.** The same tool also ran the original `evaluate_predictions`, `exact_aupro_reference` and `paired_image_bootstrap` (200 replicates, fixed seed) on synthetic masks and maps. `tests/test_metrics.py` requires identical numbers on the same platform and a relative difference ≤ 1e-6 elsewhere.

**Codec parity.** `tools/make_golden.py` ran the original functions on deterministic synthetic features (D = 64 and D = 768, two scales) for every codec in `bank.RECIPES` and three budgets, and stored payload hashes, decoded bases, anomaly maps and scores in `tests/fixtures/`. `tests/test_parity.py` requires byte-identical payloads and anomaly maps on the same platform, and on any platform requires identical decoding of the original payloads and near-identical re-encoding. The same run confirmed that the Stage 7 encoder (`encode_stage7_bank`) and the Stage 8 encoder produce byte-identical banks for `Comp-LDCT-GPTQ4`, `Comp-DCT2D-RTN4` and `Comp-INT8` (18 / 18 cases).

The original repository also locks 12 core files by SHA-256 (`data/protocol/stage4_lock_manifest.json`); those hashes refer to the files inside the Colab bundle, not to this extract.

## Data (`data/`)

130 files, from eight sources.

**83 files from the original Git repository.** They were selected from its three MANIFEST files (`sc203_bplus/results/MANIFEST.csv`, `stage7_v3_optim/MANIFEST.csv`, `stage8_paper_closure/MANIFEST.csv`).
- `tools/collect_data.py` read them from the Git object store of commit `83e9a29`.
- It restored the exact bytes whose SHA-256 the original MANIFEST lists. The experiment CSVs were written with CRLF line endings and Git had normalised them to LF, so those CSVs are stored here with CRLF again.
- All 83 match their original SHA-256.

**7 Stage 9 files from the team Google Drive.** They come from `SC203_FINAL_MODEL/12_stage9_dplo`; the owner is the Stage 9 author.
- The original repository only has the Stage 9 report, and the Drive folder has no SHA-256 manifest.
- The files were downloaded unchanged with the Google Drive connector on 2026-12-14. `tools/collect_data.py` checks that their sizes equal the Drive metadata and records their SHA-256.
- Drive file IDs:

| File | Drive ID |
| :--- | :--- |
| `stage9_0_ceiling_dev27.csv` | `1jADswo4zY7mswK63jmNdy_sSXs5Ot6oX` |
| `stage9_0_headroom_summary.json` | `1nQlzXAWBaSj4oGOnA4Jbmjih_pGO7Fl9` |
| `stage9b_pilot_summary.csv` | `1XiEPysiXHKxbYrUn5rI0RK7vA4AaQJPZ` |
| `stage9b_pilot_ablation.csv` | `1sGWoz12-juznmTxu_SXRYHToZw1GHmcD` |
| `stage9_pilot_lock.json` | `1u6XXMYDNYb-tAlHmQdWQ_TkeqpZ73lcR` |
| `stage9c_cross_family_dev27.csv` | `1ncLbQVi-j4eMtVyXkyAkAYrp94srD0NH` |
| `stage9c_low_nbuild_stress.csv` | `1lX-Pp2UpSEimZfJG1WPIi-VFJcQzw6fN` |

The Stage 9 headroom table is cross-checked against `stage9_0_headroom_summary.json`. The Pilot-8 classes are read from `stage9_pilot_lock.json`.

**2 files from the 100%-train full-frame extra-ablation track (`SC203_EXTRA_ABLATION_100PCT`).** They come from Google Drive folder `SC203_EXTRA_ABLATION_100PCT` (<https://drive.google.com/drive/folders/1iONt5bYe9aX-8iEZLomPtM8xon12h8W8>), run on Tesla T4 using 100% of the official MVTec AD (3,629 train) and VisA (8,659 train) splits with full-frame resizing and 256×256 evaluation.
- Kept strictly under `data/benchmark_100pct/` so they are never mixed with the Stage 0–9 80%-build tables.
- Downloaded unchanged via Google Drive on 2026-12-14 and recorded with SHA-256 checksums in `data/MANIFEST.csv`:

| File | Drive ID |
| :--- | :--- |
| `extra_ablation_mvtec_ad.csv` | `13nGv5hpW-hDfKIg34dLhC-uJTaf9kkPA` |
| `extra_ablation_visa.csv` | `1Av6ZbWcmTrQdh4LjilQMwI0U_ZklU-Ed` |

**6 files from the Kaggle 100%-train full-frame ablation & baseline suite (`kaggle:sc203_100pct_ablation`).** Run on Kaggle Tesla T4 GPUs using 100% of the official MVTec AD (3,629 train) and VisA (8,659 train) splits with full-frame bicubic resizing and 256×256 evaluation across all 9 ablation/baseline groups (86 arms per class), exact float64 online covariance (`streaming_pca.py`), Theorem M3 leakage diagnostics (1,350/1,350 cases), 10,000-resample paired image-cluster bootstrap, and stratified class-level BCa/sign-flip/Holm statistics.
- Kept strictly under `data/benchmark_100pct/` alongside the companion Drive extra-ablation CSVs; exact SHA-256 checksums are recorded in `data/MANIFEST.csv`:
  - `ablation_100pct_mvtec_ad_detailed.csv`, `ablation_100pct_visa_detailed.csv`
  - `bootstrap_dev27_100pct.csv`, `stats_class_level_100pct.csv`
  - `run_metadata_mvtec_ad.json`, `run_metadata_visa.json` (provenance-only metadata)

**5 files from the low-memory SOTA benchmark harness (`data/sota_lowmem/`).** Generated by `sota-lowmem-benchmark` (harness code id `dbe3cac3c36a`) on Kaggle (764 runs on Tesla T4 + 38 runs on NVIDIA L4 in the main run, 2026-12-12 to 2026-12-15, plus 360 follow-up Tesla T4 runs and the `realiad_extra` add-on on all 30 Real-IAD classes in four notebooks `ketqua_them{1..4}.zip`, 2026-12-15 to 2026-12-16).
- `sota_lowmem_per_class.csv`: 802 runs (dataset × class × method; Real-IAD 30 classes, MVTec AD 15, VisA 12), all completed with status ok and seed 0.
- `sota_lowmem_ablation_per_class.csv`: 378 rows for the 27-class ablation of the 64 KiB INT4 bank.
- `sota_lowmem_seeds_per_class.csv`: 360 rows, seeds 1 and 2 of the six stochastic harness methods on the 30 Real-IAD classes, all completed with status ok.
- `sota_lowmem_realiad_extra_per_class.csv`: 240 rows (30 Real-IAD classes × 8 configurations) from the harness add-on `addons/realiad_extra.py` (hash `c957c61c5429...`): same-feature compression baselines at 64 KiB, uncompressed PCA-FP16, LocalSubspaceAD-B seeds 0-2, and a parity re-run of the proposed bank (max difference 0.0003 pp). Supersedes the earlier 8-class files `sota_lowmem_realiad_{same_feature,multiseed}_per_class.csv`, whose rows are identical to the matching rows here.
- `sota_lowmem_run_metadata.json`: harness code id, protocol hash, STFPM and Real-IAD add-on hashes, and SHA-256 digests of the result archives (provenance only).
- The two follow-up files were produced after the seed-0 Real-IAD results had been observed (see [sota_lowmem_realiad_extra.md](../results/tables/sota_lowmem_realiad_extra.md)).
- Exported from the merged run JSONs; anomaly maps (`.npz`), raw result archives, and third-party competitor code are not redistributed here (Real-IAD is licensed under CC BY-NC-SA, and some competitor implementations such as ProCon and RAD restrict redistribution).
- STFPM-MobileNetV2 rows come from the corrected `stfpm_mbv2_official` add-on, re-run with the official code settings after part of the Real-IAD results had been observed (see notes in [sota_lowmem_comparison.md](../results/tables/sota_lowmem_comparison.md)).

**2 files from the single-device Tesla T4 latency & peak VRAM benchmark (`data/efficiency/`).** Measured on one fixed Kaggle Tesla T4 GPU (`sc203_realiad_kaggle_half_results.zip`, batch = 1, 100 timed images + 10 warmup, 25 cold reloads) across 9 detector configurations to eliminate cross-GPU runtime mixing:
- `latency_vram_same_gpu.csv`: per-method switch, backbone, scoring, and end-to-end p50/p95 latencies, FPS, and peak VRAM.
- `latency_vram_metadata.json`: device, PyTorch/Python versions, and timing settings (provenance only).

**4 files from the 57-class SubspaceAD-G compression study (`data/subspacead_g/`).** Applies `Comp-LDCT-GPTQ4` and controls directly to `SubspaceAD-G` (`vit_giant_patch14_reg4_dinov2.lvd142m`, 672 px, blocks 22–28, D = 1,536, 256×256 full-frame scoring on Tesla T4):
- `subspacead_g_realiad_per_class.csv`: 360 rows (30/30 Real-IAD classes × 12 arms), consolidated from 19 Google Colab T4 checkpoints in `SC203_FINAL_MODEL/14_subspacead_g_realiad` (`1lVaAHhXaj3hcZmAVv6G6VfXax4C-diC5`) and 11 Kaggle T4×2 checkpoints (`sc203_realiad_kaggle_half_results.zip` + `sc203_realiad_kaggle_final_results.zip`).
- `subspacead_g_dev27_per_class.csv` and `subspacead_g_dev27_contrasts.csv`: 540 per-class rows (15 MVTec AD + 12 VisA × 20 arms) and 15 paired image-cluster bootstrap contrasts exported from `sc203_subspacead_g_results_export.zip` (Drive file ID `1KAeIm_BE4aJR7rwKmtqoUlfV0rAvt15K`).
- `subspacead_g_run_metadata.json`: model settings and SHA-256 digests of the source archives (provenance only).

**21 follow-up Kaggle / Colab Tesla T4 / T4×2 files (`data/benchmark_100pct/`, `data/sota_lowmem/`, `data/efficiency/`).** Post-hoc reviewer ablations and unified systems profiling (all scripts in `experiments/`):
- `benchmark_100pct/rppca_16_32_dev27_per_class.csv` (54 rows: `RP-PCA-Tight-FP16` @ 16/32 KiB) and `benchmark_100pct/rtn4_32_128_dev27_per_class.csv` (108 rows: `Comp-LDCT-RTN4` & `Comp-RTN4` @ 32/128 KiB), extending the 100%-train Dev-27 track from 86 to 92 arms.
- `benchmark_100pct/bits_rotations_dev27_per_class.csv` (513 rows: 27 Dev-27 classes × 19 arms) and `bits_rotations_dev27_summary.json`: post-hoc 2/3/4-bit quantization and orthogonal rotation (DCT-II, Block-Hadamard-256, 3-seed Haar) sweep (`experiments/run_bits_rotations_dev27.py`, Kaggle T4×2, Python 3.13.16, PyTorch 2.11.0+cu130).
- `sota_lowmem/realiad_gptq4_vs_rtn4_per_class.csv` (180 rows: 30 Real-IAD classes × 6 arms) and `realiad_gptq4_vs_rtn4_summary.json`: paired 30-class Real-IAD ablation of `Comp-LDCT-GPTQ4` vs. `Comp-LDCT-RTN4` vs. `Comp-FP32` oracle at 64 KiB and 16 KiB (`experiments/run_realiad_gptq4_vs_rtn4.py`, Kaggle T4×2, Python 3.13.16, PyTorch 2.11.0+cu130).
- `efficiency/systems_benchmark_t4.json`: unified Tesla T4 inference, class-switch (including QR on/off and `RP-PCA-Tight-FP16`), decoded GPU bank VRAM, and offline per-class build cost (`experiments/benchmark_systems_t4.py`, Kaggle T4, PyTorch 2.11.0+cu130).
- `benchmark_100pct/gptq_optimality_dev27_per_class.csv` (2,322 rows: 27 Dev-27 classes × 86 arms) and `gptq_optimality_dev27_summary.json`: post-hoc stronger byte-matched RTN baselines, 10-pass coordinate descent, projected Hessian vs. full $C_s$, 16 KiB damping/off-diagonal/RTN sweep, 16 KiB oracle-surpass spectral decomposition, and low-sample ($N \in \{10, 20, 50\} \times 3$ seeds) stability (`experiments/run_gptq_optimality_dev27.py`, Kaggle T4×2, Python 3.13.16, PyTorch 2.11.0+cu130).
- `efficiency/systems_cpu_multisku.json`: CPU 1-thread and 4-thread codec/backbone latency, 1,000-SKU catalog resident footprint and 200-class rapid switching (CPU-4T and Tesla T4), and CPU-4T pure offline encode cost (`experiments/benchmark_cpu_multisku_systems.py`, Kaggle x86_64 + Tesla T4, PyTorch 2.11.0+cu130).
- `sota_lowmem/realiad_followup_per_class.csv` (660 rows: 22 arms × 30 Real-IAD classes) and `realiad_followup_summary.json`: post-hoc Real-IAD follow-up covering Track 1 (`DINOv2-S/14`, 6 arms, full complement + 16 KiB + break-even counts) and Track 2 (`DINOv2-B/14`, 16 byte-matched arms: stronger 4-bit RTN baselines and 2/3/4-bit controls at 16/64 KiB) (`experiments/run_realiad_followup.py`, Kaggle T4×2, Python 3.13.16, PyTorch 2.11.0+cu130).
- `sota_lowmem/realiad_followup_vitg_per_class.csv` (90 rows: 3 arms × 30 Real-IAD classes) and `realiad_followup_vitg_summary.json`: Track 3 (`DINOv2-G/14`, 672 px, blocks 22–28, D = 1,536, 64 KiB) paired `Comp-LDCT-GPTQ4` vs. `Comp-LDCT-RTN4` peak vs. `Comp-FP32` oracle control (`experiments/run_realiad_followup.py`, Kaggle T4×2, Python 3.13.16, PyTorch 2.11.0+cu130).
- `benchmark_100pct/dinov2s_16k_dev27_per_class.csv` (162 rows: 6 `DINOv2-S/14` arms × 27 Dev-27 classes) and `dinov2s_16k_dev27_summary.json`: post-hoc Dev-27 100%-train `DINOv2-S/14` full-complement and 16 KiB (`Comp-LDCT-GPTQ4`, `Comp-LDCT-RTN4` peak, `Comp-FP32` oracle) follow-up (`experiments/run_dinov2s_16k_dev27.py`, Kaggle T4×2, Python 3.13.16, PyTorch 2.11.0+cu130).
- `efficiency/systems_unified_table8.json`: unified single-run Tesla T4 GPU + 4-thread x86_64 CPU latency, decoded RAM, and peak VRAM across all 9 DINOv2-B/S/G configurations (zero blanks), isolated child-subprocess 1,000-SKU OS VmRSS scaling and 200-class switching, and end-to-end CPU-4T offline encode from covariance (`experiments/benchmark_table8_unified_systems.py`, Kaggle x86_64 + Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130).
- `benchmark_100pct/local_subspace_dev27_per_class.csv` (2,349 rows: 87 arms × 27 Dev-27 classes) and `local_subspace_dev27_summary.json`: post-hoc Local-Subspace LASQ-AD (16–256 KiB, 4/3/2-bit, uncompressed local ceilings, and 4-axis local mechanism ablations) on Dev-27 (`experiments/run_local_subspace_lasq.py --stage dev27`, Kaggle T4×2, Python 3.13.16, PyTorch 2.11.0+cu130).
- `sota_lowmem/local_subspace_realiad_per_class.csv` (1,050 rows: 35 arms × 30 Real-IAD classes) and `local_subspace_realiad_summary.json`: merged 6-shard Real-IAD 30-class Local-Subspace LASQ-AD study (`experiments/run_local_subspace_lasq.py --stage realiad` / `--stage merge`; 5 Google Colab T4 shards on Python 3.13.18 / PyTorch 2.14.1+cu130 + 1 Kaggle T4×2 shard on Python 3.13.16 / PyTorch 2.11.0+cu130; uniform default config `top2`, `fuse_eq`, `int8_res`, Empirical-Bayes shrinkage $n_0=768$).

`.gitattributes` keeps Git from changing any byte in `data/`. `data/MANIFEST.csv` has these columns:
- `path`: the file in this repository
- `source`: `git:83e9a29`, `drive:<id>`, `kaggle:sc203_100pct_ablation`, or `bench:sota-lowmem-benchmark@dbe3cac3c36a`
- `source_path`
- `sha256`, `bytes`
- `in_original_manifest`
- `line_endings`

`tests/test_data_usage.py` checks that every file feeds at least one table. The only exceptions are the lock / submission manifests and run summaries listed in `scripts/tables_extra.py: PROVENANCE_ONLY`.

## Old names

The original names (`B+`, `S2`, `C0`, `C1`, `S1`, `Raw4`, `top_fp16`, `SC203-INT4`, "v3", …) map one-to-one to the new names in [NAMING.md](../NAMING.md). Every per-class row in `results/per_class/` keeps its original label in the `legacy_label` column, and every contrast in `results/tables/statistical_contrasts.csv` keeps its original identifier in `source_contrast_id`.

## Anonymous review copy

For a double-blind submission, do not link this repository. Instead:

1. Make a copy whose `README.md` has the block between `AUTHORS-BEGIN` and `AUTHORS-END` removed.
2. Mirror it with [anonymous.4open.science](https://anonymous.4open.science), listing as terms to hide: every author name and
   GitHub handle, the owner of this repository, and the original code base's owner. Check the rendered mirror: this
   file, `NAMING.md` and `benchmark/README.md` name the original code base, which also has to be hidden.
3. Put the mirror's URL in the submission; replace it with this repository's URL in the camera-ready version.

