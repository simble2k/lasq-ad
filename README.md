# LASQ-AD: Leakage-Aware Subspace Quantization for Industrial Anomaly Localization under a Per-Class Memory Budget

Code, result files and benchmark harness for the SC203 (Scientific Method) course report
**"LASQ-AD: Leakage-Aware Subspace Quantization for Industrial Anomaly Localization under a Per-Class Memory Budget"** (2026).

[Citation](#citation) · [Results tables](results/tables/README.md) · [Method](docs/METHOD.md) · [Benchmark harness](benchmark/README.md)

[![CI](https://github.com/simble2k/lasq-ad/actions/workflows/ci.yml/badge.svg)](https://github.com/simble2k/lasq-ad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

**Training-free industrial anomaly localization with a frozen DINOv2 backbone, where the per-product "memory" of what
normal looks like shrinks from about 1.7 MB to 64 KiB. On Real-IAD this costs 1.0 pp AUPRO@5 % and 3.7 pp Pixel AP against
the uncompressed detector on the same features.**

The detector (SubspaceAD-style) fits a PCA model to the patch features of defect-free images and flags patches that
fall outside the normal subspace. The stored subspace is the only per-product cost: 1,700.85 KiB per class in FP16.
LASQ-AD stores it in 16–156 KiB with the codec **Comp-LDCT-GPTQ4** ★, whose 4-bit rounding is steered by the
covariance of normal patches so that quantization error does not leak into the anomaly score.

![Accuracy vs. memory on Dev-27](results/figures/fig1_rate_quality.png)

## Contents

- [Method in brief](#method-in-brief)
- [Main results](#main-results)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Datasets](#datasets)
- [Reproducing the report](#reproducing-the-report)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [License](#license) · [Citation](#citation) · [Acknowledgements](#acknowledgements)

## Method in brief

Methods are named by the chain of techniques they use, `<what is stored>-<rotation>-<quantizer><bits>`
(full list: [NAMING.md](NAMING.md)). The proposed codec is **Comp-LDCT-GPTQ4** ★: store the PCA **Comp**lement,
rotate it with a **L**eft **DCT**, quantize with **GPTQ** at 4 bits, re-orthonormalise with QR at load time.
**Comp-INT8** (per-column INT8, ≤ 256 KiB per class) is reported as a higher-budget reference baseline only.

1. **Store the complement, not the subspace.** On DINOv2 (768-D), the normal subspace that explains 99 % of the
   variance has about 600 directions; its orthogonal complement has only about 168. Scoring by the projection onto the
   complement gives exactly the same anomaly score as the residual from the normal subspace, with 3–4× fewer columns.
2. **Rotate before 4-bit rounding.** Eigenvector columns have a few large entries; per-column INT4 scales collapse
   everything else to zero. An orthonormal DCT along the feature axis spreads the energy (peak/L2 0.955 → 0.160) and
   is undone exactly at load time.
3. **Quantize where it matters (GPTQ) and re-orthonormalise (QR).** GPTQ uses the covariance of normal patches as its
   Hessian, so rounding errors go into directions that do not change anomaly scores. A reduced QR at load (about 1 ms)
   restores an orthonormal basis. Same bytes and same decoder as plain rounding.

Equations and implementation notes: [docs/METHOD.md](docs/METHOD.md).

## Main results

All numbers are recomputed from `data/` by `scripts/build_results.py`, and `scripts/verify.py` checks that every
number quoted here appears in a generated table. Metric: AUPRO@5 % false-positive rate. Dev-27 = 15 MVTec AD + 12 VisA
classes (equal-dataset macro). Statistics: bootstrap with a ±0.50 pp equivalence margin. Protocol and caveats:
[docs/RESULTS.md](docs/RESULTS.md).

**Which numbers match the report.** Dev-27 was scored under two protocols, so two sets of Dev-27 numbers appear in this repository:

- **Report (main tables):** 100 % of the official train split, full frame, 256×256 maps. LASQ-AD scores 84.39 AUPRO@5 at 63.97 KiB,
  and uncompressed PCA-FP16 scores 85.13 at 1,689.80 KiB ([table](results/tables/benchmark_100pct_results.md)).
- **Dev-27 rows below:** the earlier Stage 0–9 protocol (80 % build split, center-crop MVTec AD, 224×224 maps), which gives 83.27 at 64 KiB
  and 84.07 for PCA-FP16 at 1,700.85 KiB.

The two sets must not be mixed in one comparison. The Real-IAD row (89.16) is the one in the report.

| Claim | Evidence |
| :--- | :--- |
| Full rank, same detector, about 10× smaller | 156.12 KiB vs 1,700.85 KiB for PCA-FP16; 83.97 vs 84.07 AUPRO@5 ([table](results/tables/dev27_full_rank.md)) |
| Highest mean at 64 KiB among same-feature banks, but not separable from RP-PCA-Tight-FP16 | 83.27 vs PCA-LDCT-GPTQ4 80.85 and Coreset-PQ16-1NN 66.17; the +0.75 pp gap to RP-PCA-Tight-FP16 (82.52) is inconclusive. On Real-IAD that gap is also inconclusive, and RP-PCA-Tight-FP16 has higher Pixel AP (43.14 vs 40.28) ([table](results/tables/dev27_64k.md), [figure](results/figures/fig2_dev27_64k.png)) |
| Still usable at 16 KiB | 76.71 vs Comp-LDCT-RTN4 70.25 and Comp-INT8 67.16 ([table](results/tables/dev27_rate_quality.md)) |
| Each part is needed | at 64 KiB: no rotation 77.41 → left DCT 82.67 → + GPTQ 83.27 ([ablation](results/tables/ablation_64k.md)) |
| Holds on unseen data with frozen settings | KolektorSDD2 (pre-registered) 94.62 vs 94.35 for uncompressed PCA-FP16; MPDD 87.47 vs 84.17 for RP-PCA-Tight-FP16 ([table](results/tables/external_64k.md)) |
| Official hidden test (MVTec AD 2 server) | 54.55 AU-PRO / 25.07 SegF1 at 63.97 KiB ([table](results/tables/ad2_private_server.md)) |
| Real-IAD, 30 classes, against low-memory methods | 89.16 AUPRO@5 at 64 KiB per class. Significantly above AnomalyDINO-S (81.81), PatchCore WRN50 1 % (70.22), STFPM-MobileNetV2 (64.15) and four edge/lite variants; not separable from LocalSubspaceAD-B (87.09, 76,524.4 KiB per class); **below** SubspaceAD-G (91.38, DINOv2-G, 5,857.2 KiB per class). Same picture with 3 seeds ([table](results/tables/sota_lowmem_comparison.md), [seeds and same-feature baselines](results/tables/sota_lowmem_realiad_extra.md)) |
| Compresses SubspaceAD-G itself | On DINOv2-G/14 (672 px), equivalent to uncompressed FP32 (5,857.2 KiB) at full rank (91.38 vs 91.41 on Real-IAD) and at 256 KiB (91.27) ([table](results/tables/subspacead_g_compression.md)) |
| Cheap to deploy | 5,000 product types in 436.93 MiB instead of 8,429.51 MiB; Tesla T4 scoring 1.31 ms instead of 2.89 ms per image ([footprint](results/tables/multi_sku_footprint.md), [same-GPU latency and VRAM](results/tables/latency_vram_same_gpu.md)) |
| Little left for a better 4-bit quantizer | The unquantized oracle with the same columns is at most 0.18 pp above from 16 to 128 KiB ([table](results/tables/stage9_ceiling.md)) |

Every design choice and the most common questions (heads, DINOv2 blocks, damping, τ, blur, byte split, QR, error
bound, bit-width, rotation family, few build images, statistics) have their own table: start from
[results/tables/ablations.md](results/tables/ablations.md). The 100 %-train full-frame track and follow-up studies are
reported separately:
[results](results/tables/benchmark_100pct_results.md), [ablations](results/tables/benchmark_100pct_ablations.md),
[bit-width & rotations](results/tables/bits_rotations_dev27.md),
[Real-IAD GPTQ vs. RTN](results/tables/realiad_gptq4_vs_rtn4.md),
[unified T4 systems & build cost](results/tables/systems_benchmark_t4.md),
[GPTQ optimality, stronger RTN & low-N stability](results/tables/gptq_optimality_dev27.md),
[CPU latency & 1,000-SKU scaling](results/tables/systems_cpu_multisku.md),
[Real-IAD DINOv2-S/B/G follow-up](results/tables/realiad_followup.md),
[Dev-27 DINOv2-S/14 16 KiB follow-up](results/tables/dinov2s_16k_dev27.md),
[unified T4 + CPU-4T systems & isolated 1,000-SKU RSS](results/tables/systems_unified_table8.md),
[Local-Subspace LASQ-AD across Dev-27 & Real-IAD](results/tables/local_subspace_lasq.md).

### Qualitative heatmaps (100 %-train full-frame, 256×256)

Side-by-side 256×256 overlays comparing uncompressed `PCA-FP16` (full rank) against `Comp-LDCT-GPTQ4` ★ (`64 KiB`), scaled by the analytical training normal expectation $\mathrm{tr}(Q^\top \Sigma Q)$ on a shared per-row color scale:

- **Top-scoring classes (MVTec AD, VisA, Real-IAD):** [assets/heatmaps/fig_qualitative_main.png](assets/heatmaps/fig_qualitative_main.png)
- **Failure / challenging cases (`transistor`, `toothbrush`):** [assets/heatmaps/fig_qualitative_failures.png](assets/heatmaps/fig_qualitative_failures.png)
- **Per-class panels (11 PNGs):** [`assets/heatmaps/panels/`](assets/heatmaps/panels/)
- **Multi-model figures of the report (LNCS size)** (see [`assets/heatmaps/README.md`](assets/heatmaps/README.md) for qualitative figure roles/notation and [`assets/paper_figures/README.md`](assets/paper_figures/README.md) for quantitative LNCS plots):
  [dataset overview](assets/heatmaps/fig_paper_dataset_overview.png) · [main 6-col](assets/heatmaps/fig_paper_qualitative_main.png) · [main 5-col](assets/heatmaps/fig_paper_qualitative_main_5col.png) · [ablation](assets/heatmaps/fig_paper_qualitative_ablation.png) · [memory trade-off](assets/paper_figures/fig_paper_tradeoff.png) · [budget curve](assets/paper_figures/fig_paper_budget.png) · [SubspaceAD-G compression](assets/paper_figures/fig_paper_subspacead_g.png) · [Real-IAD 30-class](assets/paper_figures/fig_paper_realiad_per_class.png) · [latency & VRAM](assets/paper_figures/fig_paper_latency_vram.png)

To re-render from the stored bundles on CPU or extract maps from images on a GPU:

```bash
python scripts/render_heatmaps.py                                  # CPU: 2-model bundles/ -> PNGs + panels/
python scripts/build_fig_qualitative.py --inputs assets/heatmaps/bundles/paper_qualitative_selected.npz --preset all
python experiments/extract_heatmaps.py --dataset mvtec_ad          # GPU: MVTec AD local run
python experiments/extract_heatmaps.py --dataset visa              # GPU: VisA local run
python experiments/extract_heatmaps.py --dataset realiad --max-test-samples 120  # GPU: Real-IAD (requires HF_TOKEN)
python experiments/extract_qualitative_pool.py                     # GPU: full 26-class multi-model pool
```

## Installation

Python 3.10 or newer. The codec, the tests and the table builder run on CPU.

```bash
git clone https://github.com/simble2k/lasq-ad
cd lasq-ad
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e ".[features]"                               # optional: DINOv2 feature extraction (timm, torchvision)
```

Tested with Python 3.12 on Linux (CI) and Windows. The GPU experiments in `experiments/` and `benchmark/` have their
own requirements (see their READMEs).

## Quick start

```bash
python examples/demo_synthetic.py      # 10-second CPU demo: compress a synthetic bank with every codec
```

On your own features:

```python
from sc203 import fit_pca_spectrum, compute_build_cov_f64, encode_bank, load_bank, score_images

spectra = [fit_pca_spectrum(t) for t in build_tokens]          # one per input scale (392, 784)
covs = [compute_build_cov_f64(t)[1] for t in build_tokens]     # GPTQ Hessians
bank = encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64, covs=covs)
scores, maps = score_images(test_tokens, load_bank(bank["payload"]))
```

`sc203/features.py` extracts the tokens (two-scale DINOv2-B/14 with registers at 392 and 784 px, blocks 5–8).
Defaults follow the Stage 0–9 protocol (center-crop, 224×224 maps); for the report's full-frame track pass
`preprocessing="full-frame"` when extracting and `out_size=(256, 256)` to `score_images`.
No trained weights are needed: the method is training-free and DINOv2 weights are downloaded by `timm`.

## Datasets

Datasets are not redistributed. Download them from their owners and respect their licences.

| Dataset | Role | Source | Licence |
| :--- | :--- | :--- | :--- |
| MVTec AD | development (Dev-27) | [mvtec.com](https://www.mvtec.com/company/research/datasets/mvtec-ad) | CC BY-NC-SA 4.0 |
| VisA | development (Dev-27) | [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff) | CC BY 4.0 |
| Real-IAD | main low-memory comparison | [huggingface.co/datasets/Real-IAD/Real-IAD](https://huggingface.co/datasets/Real-IAD/Real-IAD) | CC BY-NC-SA 4.0 |
| MPDD, MVTec LOCO, MVTec AD 2 | locked holdouts | [MPDD](https://github.com/stepanje/MPDD), [MVTec](https://www.mvtec.com/company/research/datasets) | see source |
| KolektorSDD2 | pre-registered external test | [vicos.si](https://www.vicos.si/resources/kolektorsdd2/) | CC BY-NC-SA 4.0 |

Folder layouts and download helpers: [experiments/README.md](experiments/README.md) (MVTec AD, VisA, Real-IAD loaders)
and [benchmark/README.md](benchmark/README.md#datasets).

## Reproducing the report

Two levels. **(a)** Every table and figure is rebuilt from the stored per-class results in seconds on CPU:

```bash
python scripts/build_results.py        # data/ -> results/tables, results/figures, results/per_class
python scripts/verify.py               # data hashes, names, outputs up to date, links, quoted numbers
python -m pytest                       # codec parity with the original code, metrics, headline numbers
```

**(b)** The per-class results themselves are re-run from images on a GPU:

| Result | Table | Re-run from images |
| :--- | :--- | :--- |
| Stage 0–9 (80 % build split, Dev-27, holdouts, external, MVTec AD 2 server) | [dev27_64k](results/tables/dev27_64k.md), [external_64k](results/tables/external_64k.md), [ablations](results/tables/ablations.md) | Original code base at commit `83e9a29` ([docs/PROVENANCE.md](docs/PROVENANCE.md)); the codec in `sc203/` is checked bank-for-bank against it by `tests/test_parity.py` |
| 100 %-train full-frame track | [benchmark_100pct_results](results/tables/benchmark_100pct_results.md) | `python -m experiments.run_ablation_100pct` ([experiments/README.md](experiments/README.md)) |
| Low-memory comparison on Real-IAD, MVTec AD, VisA | [sota_lowmem_comparison](results/tables/sota_lowmem_comparison.md), [sota_lowmem_realiad_extra](results/tables/sota_lowmem_realiad_extra.md) | `benchmark/` harness, `code_id dbe3cac3c36a` ([benchmark/README.md](benchmark/README.md)) |
| SubspaceAD-G compression (57 classes) | [subspacead_g_compression](results/tables/subspacead_g_compression.md) | `python -m experiments.run_subspacead_g --dataset all` |
| Same-GPU latency and VRAM | [latency_vram_same_gpu](results/tables/latency_vram_same_gpu.md), [systems_benchmark_t4](results/tables/systems_benchmark_t4.md) | `python -m experiments.benchmark_latency_vram` / `python experiments/benchmark_systems_t4.py` |
| Bit-width, rotation & Real-IAD GPTQ follow-ups | [bits_rotations_dev27](results/tables/bits_rotations_dev27.md), [realiad_gptq4_vs_rtn4](results/tables/realiad_gptq4_vs_rtn4.md) | `python experiments/run_bits_rotations_dev27.py` / `python experiments/run_realiad_gptq4_vs_rtn4.py` |
| GPTQ optimality, stronger RTN, oracle mechanism & low-N | [gptq_optimality_dev27](results/tables/gptq_optimality_dev27.md) | `python experiments/run_gptq_optimality_dev27.py` |
| CPU latency, 1,000-SKU scaling & CPU encode cost | [systems_cpu_multisku](results/tables/systems_cpu_multisku.md) | `python experiments/benchmark_cpu_multisku_systems.py` |
| Real-IAD DINOv2-S/B/G follow-up | [realiad_followup](results/tables/realiad_followup.md) | `python experiments/run_realiad_followup.py` |
| Dev-27 DINOv2-S/14 16 KiB follow-up | [dinov2s_16k_dev27](results/tables/dinov2s_16k_dev27.md) | `python experiments/run_dinov2s_16k_dev27.py` |
| Unified T4 + CPU-4T systems & isolated 1,000-SKU RSS | [systems_unified_table8](results/tables/systems_unified_table8.md) | `python experiments/benchmark_table8_unified_systems.py` |
| Local-Subspace LASQ-AD (Dev-27 87 arms + Real-IAD 30 classes) | [local_subspace_lasq](results/tables/local_subspace_lasq.md) | `python experiments/run_local_subspace_lasq.py --stage dev27\|realiad\|merge` |

Where each data file comes from (commit, archive, SHA-256): [docs/PROVENANCE.md](docs/PROVENANCE.md) and
[data/MANIFEST.csv](data/MANIFEST.csv).

## Repository structure

| Path | Contents |
| :--- | :--- |
| [`sc203/`](sc203/) | The codec and detector: PCA (`pca.py`), rotations (`rotation.py`), INT8 / INT4 RTN / MSE-clip / GPTQ quantizers (`quantizers.py`), byte-budgeted bank and QR loader (`bank.py`), scoring (`scoring.py`), metrics (`metrics.py`), class-level statistics (`stats.py`), feature extractors (`features.py`), method names (`naming.py`) |
| [`experiments/`](experiments/README.md) | GPU runners: 100 %-train ablation suite, SubspaceAD-G compression, latency/VRAM profiler, dataset loaders, same-feature baselines |
| [`benchmark/`](benchmark/README.md) | Harness of the low-memory comparison (competitor code fetched at pinned commits, not redistributed) |
| [`data/`](data/README.md) | 130 per-class result files with SHA-256 in `data/MANIFEST.csv` |
| [`results/`](results/tables/README.md) | Generated tables (Markdown + CSV), figures (PNG + SVG) and per-class rows |
| [`assets/heatmaps/`](assets/heatmaps/) | Qualitative 256×256 heatmaps, per-class [`panels/`](assets/heatmaps/panels/), and compressed bundles (`scripts/render_heatmaps.py`) |
| [`docs/`](docs/) | [METHOD](docs/METHOD.md), [RESULTS](docs/RESULTS.md), [PROVENANCE](docs/PROVENANCE.md) |
| [`examples/`](examples/), [`tests/`](tests/), [`scripts/`](scripts/), [`tools/`](tools/) | CPU demo; tests; table builder and integrity gates; one-off tools that pulled data and parity fixtures from the original code base |

## Limitations

Reported in full in [docs/RESULTS.md](docs/RESULTS.md):

- On Real-IAD the much larger SubspaceAD-G (DINOv2-G, 5,857.2 KiB per class) is 2.22 pp better; image-level AUROC is
  the weakest metric of the proposed bank (87.59).
- The shared DINOv2-B backbone costs 124.6 MiB, so a small network such as STFPM-MobileNetV2 needs less total memory
  when only a few product types are stored ([table](results/tables/sota_lowmem_comparison.md)).
- On the MVTec AD 2 public split the PCA-side codecs score higher AUPRO@5 (44.86 vs 40.13) while ours keeps higher
  Pixel AP (26.99 vs 21.10); on WideResNet-50 features the complement does not help.
- INT4 results move by about 0.1 pp with the GPU batch size (83.17 in Stage 7 vs 83.27 in Stage 8).
- The complement scoring itself is known (near-zero-variance PCA directions); the contribution is storing and
  quantizing it under a byte budget.

## License

Code: [MIT](LICENSE). Result files in `data/` and `results/` (our measurements): CC BY 4.0. The datasets, the DINOv2
weights (Apache-2.0) and the competitor code fetched by `benchmark/` keep their own licences; per-class numbers on
Real-IAD, MVTec AD and KolektorSDD2 are derived from CC BY-NC-SA data and are meant for research use.

## Citation

```bibtex
@techreport{lasqad2026,
  title       = {{LASQ-AD}: Leakage-Aware Subspace Quantization for Industrial Anomaly Localization
                 under a Per-Class Memory Budget},
  author      = {Truong, Quang Bao Duong and Vo, Gia Minh and Tran, Quoc Huy and Pham, Quoc Bao and Do, Trong Le},
  institution = {Faculty of Information Technology, University of Science, Vietnam National University, Ho Chi Minh City},
  type        = {{SC203} course report},
  year        = {2026}
}
```

## Acknowledgements

We build on [DINOv2](https://github.com/facebookresearch/dinov2), SubspaceAD and GPTQ, and compare with the public
implementations listed in [`benchmark/third_party.lock.json`](benchmark/third_party.lock.json) (AnomalyDINO, PatchCore
and PaDiM via [anomalib](https://github.com/open-edge-platform/anomalib), STFPM, ProCon, RAD, ADiT and others). We
thank the authors of MVTec AD, VisA, Real-IAD, MPDD and KolektorSDD2 for releasing their data.

## Authors

- **Truong Quang Bao Duong** ([`baoduong2342007`](https://github.com/baoduong2342007)): method, Stage 0–9 experiments and the original code.
- **Vo Gia Minh** ([`MikaelVo639`](https://github.com/MikaelVo639)): low-memory comparison on Real-IAD, MVTec AD and VisA, and the benchmark harness.
- **Tran Quoc Huy** ([`tqhuy0602`](https://github.com/tqhuy0602)): repository review and verification.
- **Pham Quoc Bao** ([`simble2k`](https://github.com/simble2k)): companion baseline replication and this repository.
- **Do Trong Le**: mentor.

Faculty of Information Technology, University of Science, Vietnam National University, Ho Chi Minh City.

This repository is a curated, renamed extract of
[`baoduong2342007/sc203-subspace-compression`](https://github.com/baoduong2342007/sc203-subspace-compression) at
commit `83e9a29`; old internal names map to the new ones in [NAMING.md](NAMING.md).
