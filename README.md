# SC203 — Kilobyte-Scale Quantized Subspaces for Small-Defect Localization

**Training-free industrial anomaly localization with a frozen DINOv2 backbone, where the per-product "memory" of what normal looks like shrinks from ~1.7 MB to 64 KiB with almost no loss in accuracy.**

The detector (SubspaceAD-style) fits a PCA model to the patch features of defect-free images and flags patches that fall outside the normal subspace. The stored subspace is the only per-product cost: 1,700.85 KiB per class in FP16. This repository contains our proposed 4-bit compression codec (`Comp-LDCT-GPTQ4`), the code that implements it alongside reference baselines and ablations, the important result files, and presentation-ready tables and figures.

![Accuracy vs. memory on Dev-27](results/figures/fig1_rate_quality.png)

## Proposed model (and INT8 reference baseline)

Models are named by the chain of techniques they use: `<what is stored>-<rotation>-<quantizer><bits>` ([full name list](NAMING.md)).

| Name | Technique chain | Role / budget | Old names |
| :--- | :--- | :--- | :--- |
| **Comp-LDCT-GPTQ4** ★ | store the **Comp**lement → **L**eft **DCT** rotation → **GPTQ** 4-bit → QR at load | **Proposed model** (16–156 KiB per class) | `S2`, `SC203-INT4`, `SC203_S2_64`, "v3" on the 10 Dec mentor slides |
| **Comp-INT8** | store the PCA **Comp**lement → per-column **INT8** → QR at load | Higher-budget INT8 reference baseline (≤ 256 KiB per class) | `SC203 B+`, `B+`, `B0`, `SC203-INT8` |

> "v3" used to mean two different models (`C0` in the registry, `S2` on the slides). They are now **Comp-DCT2D-RTN4** (the first INT4 codec) and **Comp-LDCT-GPTQ4** (the final one).

## How it works, in three ideas

1. **Store the complement, not the subspace.** On DINOv2 (768-D), the normal subspace that explains 99 % of the variance has ~600 directions; its orthogonal complement has only ~168. Scoring by the projection onto the complement gives exactly the same anomaly score as the residual from the normal subspace, with 3–4× fewer columns to store. Under a byte cap, the complement keeps the directions that actually reveal defects.
2. **Rotate before 4-bit rounding.** Eigenvector columns have a few large entries; per-column INT4 scales collapse everything else to zero. An orthonormal DCT along the feature axis spreads the energy (peak/L2 0.955 → 0.160) and is undone exactly at load time.
3. **Quantize where it matters (GPTQ) and re-orthonormalise (QR).** GPTQ uses the covariance of normal patches as its Hessian, so rounding errors are pushed into directions that do not change anomaly scores. A reduced QR at load (~1 ms) restores an orthonormal basis. Same bytes, same decoder as plain rounding.

Details and equations: [docs/METHOD.md](docs/METHOD.md).

## Headline results

All numbers are recomputed from `data/` by `scripts/build_results.py` and checked by `tests/test_headlines.py` against the original reports. Protocol: AUPRO@5 % false-positive rate, Dev-27 = 15 MVTec AD + 12 VisA classes (equal-dataset macro), paired image-cluster bootstrap with a ±0.50 pp equivalence margin. Full explanation and caveats: [docs/RESULTS.md](docs/RESULTS.md).

| Claim | Evidence |
| :--- | :--- |
| Full rank, same detector, ~10× smaller | Comp-LDCT-GPTQ4 stores 156.12 KiB vs 1,700.85 KiB for PCA-FP16 and scores 83.97 vs 84.07 AUPRO@5 ([table](results/tables/dev27_full_rank.md)) |
| Best at 64 KiB among same-feature methods | Comp-LDCT-GPTQ4 83.27 vs RP-PCA-Tight-FP16 82.52, PCA-LDCT-GPTQ4 80.85, Coreset-PQ16-1NN 66.17 ([table](results/tables/dev27_64k.md), [figure](results/figures/fig2_dev27_64k.png)) |
| Still usable at 16 KiB | Comp-LDCT-GPTQ4 76.71 vs Comp-LDCT-RTN4 70.25 and Comp-INT8 67.16 ([table](results/tables/dev27_rate_quality.md)) |
| Each part is needed | at 64 KiB: no rotation 77.41 → left DCT 82.67 → + GPTQ 83.27 ([ablation](results/tables/ablation_64k.md)) |
| Holds on unseen data with frozen settings | KolektorSDD2 (pre-registered) 94.62 vs 94.35 for uncompressed PCA-FP16; MPDD 87.47 vs 84.17 for RP-PCA-Tight-FP16 ([table](results/tables/external_64k.md), [figure](results/figures/fig3_external_64k.png)) |
| Official hidden test (MVTec AD 2 server) | Comp-INT8 @ 248.90 KiB: 56.08 AU-PRO / 25.17 SegF1; Comp-LDCT-GPTQ4 @ 63.97 KiB: 54.55 / 25.07 ([table](results/tables/ad2_private_server.md)) |
| Cheap to deploy | 5,000 product types in 436.93 MiB instead of 8,429.51 MiB; on Tesla T4, DINOv2-B scoring drops from 2.89 to 1.31 ms (switch 8.28 → 4.34 ms, 61.79 ms end-to-end, 225.2 MiB VRAM) and SubspaceAD-G scoring drops from 5.17 to 1.61 ms at 256 KiB ([footprint](results/tables/multi_sku_footprint.md), [latency](results/tables/latency_profile.md), [same-GPU latency & VRAM](results/tables/latency_vram_same_gpu.md)) |
| Beats low-memory SOTA on Real-IAD (30 classes) | Comp-LDCT-GPTQ4 @ 64 KiB reaches 89.16 AUPRO@5 vs AnomalyDINO-S 81.81, PatchCore WRN50 1% 70.22, STFPM-MobileNetV2 64.15; same ranking with 3 seeds on all 30 classes ([table](results/tables/sota_lowmem_comparison.md), [seeds](results/tables/sota_lowmem_realiad_extra.md)) |
| Compresses `SubspaceAD-G` 13.7–22.9× within ±0.15 pp (57 classes) | On DINOv2-G/14 (672 px), Comp-LDCT-GPTQ4 is EQUIV to uncompressed FP32 (5,857.2 KiB) at full rank (91.38 vs 91.41 Real-IAD, 13.8×; 85.55 vs 85.57 Dev-27, 13.7×) and 256 KiB (91.27 / 85.43, 22.9×) ([table](results/tables/subspacead_g_compression.md)) |
| Little left for a better 4-bit quantizer | The unquantized oracle with the same columns is at most 0.18 pp above Comp-LDCT-GPTQ4 from 16 to 128 KiB (Stage 9) ([table](results/tables/stage9_ceiling.md), [figure](results/figures/fig5_quantization_headroom.png)) |

**Ablations and robustness.** Every design choice and the usual reviewer questions (heads, DINOv2 blocks, damping, τ, blur and fusion, byte split, QR, the MVTec AD 2 reversal, the error bound, few build images, full-frame MVTec AD, class-level statistics, Stage 9) have their own table; start from **[results/tables/ablations.md](results/tables/ablations.md)**. A separate 100%-official-train full-frame (256×256) track is stored under `data/benchmark_100pct/` and kept strictly separate from the Stage 0–9 (80% build split) tables, consolidated into **[100%-train results](results/tables/benchmark_100pct_results.md)** (64 KiB comparison, rate–quality, quantization ceiling, cross-backbone, 17 paired bootstrap & class-level contrasts) and **[100%-train ablations](results/tables/benchmark_100pct_ablations.md)** (rotation × quantizer, Hessian, M3 bound, resolutions, block depth, post-processing, allocation, sensitivity).

**Limits we report openly** (see [docs/RESULTS.md](docs/RESULTS.md)): on the MVTec AD 2 public split the PCA-side codecs score higher AUPRO@5 (44.86 vs 40.13) while ours keeps higher Pixel AP (26.99 vs 21.10); on non-DINOv2 backbones (WideResNet-50) the complement trick does not help; INT4 results move by ~0.1 pp with the GPU batch size (83.17 in Stage 7 vs 83.27 in Stage 8); DINOv2 blocks 5–9 would score higher on Dev-27 (84.52 vs 83.66 for the first INT4 codec) but blocks 5–8 were frozen before the blind evaluation.

## Repository map

| Path | What is inside |
| :--- | :--- |
| [`sc203/`](sc203/) | Core algorithm: PCA (`pca.py`), rotations (`rotation.py`), INT8 / INT4 RTN / MSE-clip / GPTQ quantizers (`quantizers.py`), byte-budgeted bank + QR loader (`bank.py`), scoring (`scoring.py`), evaluation metrics (`metrics.py`), class-level BCa / sign-flip / Holm statistics (`stats.py`), DINOv2 / CLIP / WideResNet-50 feature extractors (`features.py`), the naming table (`naming.py`) |
| [`experiments/`](experiments/README.md) | Platform-agnostic GPU experiment runners: 100%-train full-frame ablation suite (`run_ablation_100pct.py`), unified 57-class `SubspaceAD-G` compression suite (`run_subspacead_g.py`), controlled single-GPU latency/VRAM profiler (`benchmark_latency_vram.py`), streaming `float64` PCA, and MVTec AD / VisA / Real-IAD loaders |
| [`results/tables/`](results/tables/README.md) | Presentation tables (Markdown + CSV) with the new names; [`ablations.md`](results/tables/ablations.md) indexes the ablations |
| [`results/figures/`](results/figures/) | Slide-ready figures (PNG + SVG) |
| [`results/per_class/`](results/per_class/) | Per-class numbers behind every table, with the new names and the original label |
| [`data/`](data/README.md) | 109 result files: 83 byte-identical to the original repository (SHA-256 checked against its manifests), 7 Stage 9 files from the team Drive, 8 files from the 100%-train full-frame track (2 Drive extra-ablation CSVs + 6 Kaggle 86-arm ablation/bootstrap/metadata files), 5 exported low-memory SOTA benchmark files (`data/sota_lowmem/`), 4 files from the 57-class SubspaceAD-G compression study (`data/subspacead_g/`), and 2 single-device Tesla T4 latency/VRAM files (`data/efficiency/latency_vram_*`; all hashes in `data/MANIFEST.csv`) |
| [`docs/`](docs/) | [METHOD](docs/METHOD.md), [RESULTS](docs/RESULTS.md), [PROVENANCE](docs/PROVENANCE.md) |
| [`examples/demo_synthetic.py`](examples/demo_synthetic.py) | 10-second CPU demo: compress a synthetic bank with every codec |
| [`scripts/`](scripts/) | `build_results.py` (tables + figures), `make_naming_doc.py`, `verify.py` |
| [`tests/`](tests/) | Parity with the original code (codecs and metrics), math properties, naming coverage, headline numbers, every data file used |
| [`tools/`](tools/) | One-off maintainer tools that pulled data and parity fixtures from the original repository |

## Reproduce

```powershell
python -m venv .venv; .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python examples/demo_synthetic.py                      # CPU demo
python -m pytest                                       # parity, math, naming, headline numbers
python scripts/verify.py                               # data hashes, names, results up to date, links
python scripts/build_results.py                        # rebuild results/ from data/
```

Using the codec on your own features:

```python
from sc203 import fit_pca_spectrum, compute_build_cov_f64, encode_bank, load_bank, score_images

spectra = [fit_pca_spectrum(t) for t in build_tokens]          # one per input scale (392, 784)
covs = [compute_build_cov_f64(t)[1] for t in build_tokens]     # GPTQ Hessians
bank = encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64, covs=covs)
scores, maps = score_images(test_tokens, load_bank(bank["payload"]))
```

Real images need `timm` + `torchvision` (`sc203/features.py`) and, in practice, a GPU; the datasets are not redistributed here. Defaults follow the locked Stage 0–9 protocol (two-scale DINOv2 at fixed `392` and `784` px, fixed blocks `5–8`, `center-crop`, and `224×224` anomaly maps); for the 100%-train full-frame track, pass `preprocessing="full-frame"` when extracting tokens and `out_size=(256, 256)` to `score_images` (single-scale backbones such as CLIP ViT-B/16 and WideResNet-50 automatically default to unit scale weight `[1.0]`).

**What is not runnable from this repository.** The encoders of the proposed model, its INT8 reference baseline, and its INT4 ablations are here (column *Code here* in [NAMING.md](NAMING.md)). The same-feature baselines (RP-PCA, coresets, Gaussians), the Stage 9 optimisers, the dataset loaders and the GPU experiment runners are not: this repository holds their result files, and their code lives in the original repository at commit `83e9a29` ([docs/PROVENANCE.md](docs/PROVENANCE.md)).

## Authors and provenance

SC203 Research Team (APCS, VNU-HCM):

- **Truong Quang Bao Duong** (GitHub `baoduong2342007`) — method, Stage 0–9 experiments and the original code.
- `simble2k` — companion baseline replication (RTX 5050) and this presentation repository.
- `tqhuy0602` (Trần Quốc Huy) — repository review and verification.
- `MikaelVo639` — low-memory SOTA comparison (Real-IAD, MVTec AD, VisA) and multi-backbone track.

This repository is a curated, renamed extract of [`baoduong2342007/sc203-subspace-compression`](https://github.com/baoduong2342007/sc203-subspace-compression) at commit `83e9a29`. The code in `sc203/` is copied from it function by function; `tests/test_parity.py` and `tests/test_metrics.py` check byte-identical banks and identical metrics against the original implementation. See [docs/PROVENANCE.md](docs/PROVENANCE.md).
