# Low-memory benchmark harness (Real-IAD, MVTec AD, VisA)

This folder is the harness that produced every number in
[`results/tables/sota_lowmem_comparison.md`](../results/tables/sota_lowmem_comparison.md) and
[`results/tables/sota_lowmem_realiad_extra.md`](../results/tables/sota_lowmem_realiad_extra.md).
It runs the proposed bank and every competitor through the same loader, the same splits, the same 256×256 full-frame
scoring and the same memory accounting, one model per class.

**Harness version.** Every result file stores a `code_id`, the SHA-256 of `harness/*.py`, `PROTOCOL.md`,
`third_party.lock.json` and `weights.lock.json` (see `harness/version.py`). All published runs have
`code_id = dbe3cac3c36a`; these files are byte-identical to the ones that produced them. Run
`python -c "from harness.version import code_id; print(code_id())"` in this folder to check. Code outside those
files (`scripts/`, `addons/`) does not change the id; each add-on result stores the add-on's own SHA-256.

`PROTOCOL.md` is the frozen protocol (written in Vietnamese before the Real-IAD runs, part of the `code_id`, so it is
not edited). Its content in short:

- **Data.** Real-IAD, 30 classes, all 5 views, one model per class (36,465 train / 114,585 test images) is the main
  test. MVTec AD (15) and VisA (12), official splits, are development sets and not blind for the proposed model.
- **Methods** (frozen 2026-12-12, before any Real-IAD result). Proposed bank at 64 KiB per class; a higher-budget
  INT8 reference bank; training-free baselines (PatchCore-Lite, PaDiM-Lite, PatchCore-Edge, PaDiM-Edge, PatchCore
  WRN50 1 %, SubspaceAD-G, LocalSubspaceAD-B re-implemented, AnomalyDINO-S); small trained networks (STFPM-MobileNetV2).
  ProCon, RAD and ADiT were optional and ran on 10 Real-IAD classes only.
- **Primary test.** AUPRO@5 % on Real-IAD, proposed bank against every competitor that finished all 30 classes.
  Classes are the unit: 10,000 bootstrap resamples over classes, Wilcoxon signed-rank, Holm; ±0.50 pp equivalence margin.
- **Memory.** Shared network bytes and per-class bytes are reported separately; total = shared + N × per class.

Deviations found after the protocol was frozen are documented in [`addons/README.md`](addons/README.md): STFPM was
re-run with the settings of its official code, and the seeds 1-2 and same-feature baselines were added after the
seed-0 Real-IAD results had been seen.

## Setup

Linux with an NVIDIA GPU (all published runs: Kaggle, Tesla T4, Python 3.12). The proposed model's encoder is
imported from the authors' original code base, pinned to one commit.

```bash
cd benchmark
python3.12 -m venv .venv && source .venv/bin/activate
pip install uv
uv pip install -r env/requirements-linux.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match

# original code of the proposed model (read-only, pinned)
git clone https://github.com/baoduong2342007/sc203-subspace-compression ../../sc203-subspace-compression
git -C ../../sc203-subspace-compression checkout 83e9a29
export BENCH_TEAM=$(realpath ../../sc203-subspace-compression)

python scripts/fetch_third_party.py      # competitor code at the commits in third_party.lock.json (not redistributed here)
python scripts/download_weights.py       # pretrained weights; revisions and SHA-256 in weights.lock.json
python scripts/extract_aux.py .          # auxiliary images some baselines need
python -m pytest -q tests                # metric parity with the original code, bundle and fixture checks
```

`env/requirements.in` lists the direct dependencies; `env/requirements-linux.txt` is the fully pinned lock used for
every published run.

### Datasets

Set the dataset folders with environment variables (defaults in `harness/paths.py`):

| Variable | Dataset | How to get it |
| :--- | :--- | :--- |
| `BENCH_MVTEC` | MVTec AD | [mvtec.com](https://www.mvtec.com/company/research/datasets/mvtec-ad) (CC BY-NC-SA 4.0), or `sc203_bplus.datasets_extra.ensure_dataset("mvtec_ad", <dir>)` from the pinned original code |
| `BENCH_VISA` | VisA | [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff) (CC BY 4.0), or `ensure_dataset("visa", <dir>)` |
| `BENCH_REALIAD` | Real-IAD (1024 px) | Accept the conditions on [huggingface.co/datasets/Real-IAD/Real-IAD](https://huggingface.co/datasets/Real-IAD/Real-IAD) (CC BY-NC-SA 4.0), run `hf auth login`, then `python scripts/prepare_realiad.py` (resumable; `--classes <c>` for one class) |

Results go to `BENCH_RUNS` (default `results/runs/`), one JSON per run:
`<dataset>/<full|native>/<method>/<class>_s<seed>.json`, plus the anomaly maps as `.npz`.

## Running

```bash
python -m harness.run --method ours_s2_64k --dataset mvtec_ad --cls bottle     # one method, one class
python -m harness.suite --dataset realiad --methods padim_edge stfpm_mbv2 --seeds 0 1 2
python -m harness.pipeline realiad                                             # the frozen Real-IAD stage, skips finished runs
python -m harness.pipeline status
python -m harness.report  --dataset realiad                                    # class means (methods with every class)
python -m harness.compare --dataset realiad --ref ours_s2_64k --metric aupro_05 # paired test over classes
```

Method ids are in `harness/registry.py`. Mapping to the names used in the paper and in `results/`:

| Method id | Name in the tables |
| :--- | :--- |
| `ours_s2_64k` | Comp-LDCT-GPTQ4 ★ (64 KiB per class) |
| `ours_bplus_256k` | Comp-INT8 (256 KiB per class, reference) |
| `subspacead_g`, `local_subspace_b`, `anomalydino_s` | SubspaceAD-G, LocalSubspaceAD-B (re-implemented), AnomalyDINO-S |
| `patchcore_wrn50_1pct`, `patchcore_edge`, `patchcore_lite_paper`, `padim_edge`, `padim_lite` | PatchCore WRN50 1 %, PatchCore-Edge, PatchCore-Lite (paper formula), PaDiM-Edge, PaDiM-Lite |
| `stfpm_mbv2_official` (add-on) | STFPM-MobileNetV2 |
| `procon`, `rad`, `adit_small`, `adit_base` | ProCon, RAD, ADiT-S, ADiT-B (10 Real-IAD classes) |

Add-ons (not part of the `code_id`):

```bash
python addons/stfpm_official.py --dataset realiad --cls audiojack --seed 0          # corrected STFPM
python addons/realiad_extra.py  --dataset realiad --cls audiojack --out results/extra  # same-feature baselines + LocalSubspaceAD-B seeds
```

## From runs to the tables of this repository

The published runs were split over several Kaggle notebooks; each produced a result archive. They are merged and
exported with:

```bash
python scripts/merge_results.py ketqua_phan1.zip ketqua_phan2.zip ketqua_phan3_FINAL.zip ketqua_stfpm.zip   # seed 0
python scripts/merge_extra.py   ketqua_them1.zip ketqua_them2.zip ketqua_them3.zip ketqua_them4.zip   # seeds 1-2 + add-on
python scripts/export_for_repo.py ../data/sota_lowmem                                                # per-class CSVs
cd .. && python scripts/build_results.py                                                             # tables in results/
```

The merge scripts refuse archives with a different `code_id`, different splits, or conflicting files. The result
archives and anomaly maps are not redistributed (Real-IAD's licence); `data/sota_lowmem/sota_lowmem_run_metadata.json`
records their SHA-256.

## Compute

Measured fit + test time summed over the stored run files (data download and unpacking not included): 87.6 GPU hours
for the 802 seed-0 runs (Tesla T4; 38 runs on an NVIDIA L4), 25.8 GPU hours for the 360 seed-1/2 runs and 20.7 GPU
hours for the `realiad_extra` add-on on 30 classes (Tesla T4). Example: the proposed bank on Real-IAD `audiojack`
fits in 245 s and scores 3,815 test images at 0.127 s per image including I/O.
