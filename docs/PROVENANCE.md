# Provenance

## Source

- Repository: [`baoduong2342007/sc203-subspace-compression`](https://github.com/baoduong2342007/sc203-subspace-compression), commit `83e9a29cca2013c86443b12bdd2ee5ac2d2b787d` (branch `main`, "Add 3-tier SC203-* model registry …").
- Full experiment archive (caches, MVTec AD 2 submission tarballs, figures, Colab bundles): Google Drive folder `SC203_FINAL_MODEL` (<https://drive.google.com/drive/folders/1cpKJ78CwmpLPKRYYzScuE_r3V0bmqAvN>), access managed by the team.
- Everything in this repository was extracted from that commit; nothing was re-run on GPUs for it.

## Code (`sc203/`)

Every function was copied from the original package with its body unchanged; only module layout, public names and docstrings changed. Each module docstring lists its source functions. The main ones:

| Here | Original |
| :--- | :--- |
| `pca.fit_pca_spectrum`, `pca.select_basis` | `sc203_bplus/subspace_codec.py` |
| `pca.compute_build_cov_f64` | `sc203_bplus/runners/stage7_v3_optim.py` |
| `quantizers.quantize_int4_columns` (+ Hessian / clip helpers) | `sc203_bplus/stage8_mechanisms.py: quantize_s2_gptq_generalized` |
| `bank.encode_class_bank`, `bank.load_class_bank` | `sc203_bplus/subspace_codec.py` |
| `bank.encode_int4_bank` | `sc203_bplus/stage8_mechanisms.py: encode_stage8_subspace_bank` |
| `scoring.*` | `sc203_bplus/subspace_codec.py` |
| `features.extract_tokens` | `sc203_bplus/features.py: extract_single_pass_features` (final-model path only) |

Not carried over: the Stage 0–9 GPU runners, Colab notebooks, Drive checkpointing, runtime lock guards, metric and bootstrap code (the numbers in `data/` were produced by them).

**Parity.** `tools/make_golden.py` ran the original functions on deterministic synthetic features (D = 64 and D = 768, two scales) for every codec in `bank.RECIPES` and three budgets, and stored payload hashes, decoded bases, anomaly maps and scores in `tests/fixtures/`. `tests/test_parity.py` requires byte-identical payloads and anomaly maps on the same platform, and on any platform requires identical decoding of the original payloads and near-identical re-encoding. The same run confirmed that the Stage 7 encoder (`encode_stage7_bank`) and the Stage 8 encoder produce byte-identical banks for `Comp-LDCT-GPTQ4`, `Comp-DCT2D-RTN4` and `Comp-INT8` (18 / 18 cases).

The original repository also locks 12 core files by SHA-256 (`data/protocol/stage4_lock_manifest.json`); those hashes refer to the files inside the Colab bundle, not to this extract.

## Data (`data/`)

61 files selected from the three original MANIFEST files (`sc203_bplus/results/MANIFEST.csv`, `stage7_v3_optim/MANIFEST.csv`, `stage8_paper_closure/MANIFEST.csv`). `tools/collect_data.py` read them from the Git object store of commit `83e9a29` and restored the exact bytes whose SHA-256 the original MANIFEST lists: the experiment CSVs were written with CRLF line endings and Git had normalised them to LF, so 32 CSVs are stored here with CRLF again. All 61 files match their original SHA-256. `.gitattributes` keeps Git from touching them.

`data/MANIFEST.csv` columns: `path` (here), `source_path` (original repository), `source_commit`, `sha256`, `bytes`, `in_original_manifest`, `line_endings`.

## Old names

The original names (`B+`, `S2`, `C0`, `C1`, `S1`, `Raw4`, `top_fp16`, `SC203-INT4`, "v3", …) map one-to-one to the new names in [NAMING.md](../NAMING.md). Every per-class row in `results/per_class/` keeps its original label in the `legacy_label` column, and every contrast in `results/tables/statistical_contrasts.csv` keeps its original identifier in `source_contrast_id`.
