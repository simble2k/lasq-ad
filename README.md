# SC203 — Kilobyte-Scale Quantized Subspaces for Small-Defect Localization

**Training-free industrial anomaly localization with a frozen DINOv2 backbone, where the per-product "memory" of what normal looks like shrinks from ~1.7 MB to 64 KiB with almost no loss in accuracy.**

The detector (SubspaceAD-style) fits a PCA model to the patch features of defect-free images and flags patches that fall outside the normal subspace. The stored subspace is the only per-product cost: 1,700.85 KiB per class in FP16. This repository contains the two compression codecs we propose, the code that implements them, the important result files, and presentation-ready tables and figures.

![Accuracy vs. memory on Dev-27](results/figures/fig1_rate_quality.png)

## The two proposed models

Models are named by the chain of techniques they use: `<what is stored>-<rotation>-<quantizer><bits>` ([full name list](NAMING.md)).

| Name | Technique chain | Use it for | Old names |
| :--- | :--- | :--- | :--- |
| **Comp-INT8** ★ | store the PCA **Comp**lement → per-column **INT8** → QR at load | ≤ 256 KiB per class, highest fidelity | `SC203 B+`, `B+`, `B0`, `SC203-INT8` |
| **Comp-LDCT-GPTQ4** ★ | store the **Comp**lement → **L**eft **DCT** rotation → **GPTQ** 4-bit → QR at load | 16–156 KiB per class | `S2`, `SC203-INT4`, `SC203_S2_64`, "v3" on the 10 Dec mentor slides |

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
| Cheap to deploy | 5,000 product types in 436.93 MiB instead of 8,429.51 MiB; switching product on CPU: 5.73 ms load + 5.12 ms scoring ([footprint](results/tables/multi_sku_footprint.md), [latency](results/tables/latency_profile.md)) |

**Limits we report openly** (see [docs/RESULTS.md](docs/RESULTS.md)): on the MVTec AD 2 public split the PCA-side codecs score higher AUPRO@5 (44.86 vs 40.13) while ours keeps higher Pixel AP (26.99 vs 21.10); on non-DINOv2 backbones (WideResNet-50) the complement trick does not help; INT4 results move by ~0.1 pp with the GPU batch size (83.17 in Stage 7 vs 83.27 in Stage 8).

## Repository map

| Path | What is inside |
| :--- | :--- |
| [`sc203/`](sc203/) | Core algorithm (~1,700 lines incl. docstrings): PCA (`pca.py`), rotations (`rotation.py`), INT8 / INT4 RTN / MSE-clip / GPTQ quantizers (`quantizers.py`), byte-budgeted bank + QR loader (`bank.py`), scoring (`scoring.py`), DINOv2 features (`features.py`), the naming table (`naming.py`) |
| [`results/tables/`](results/tables/README.md) | Presentation tables (Markdown + CSV) with the new names |
| [`results/figures/`](results/figures/) | Slide-ready figures (PNG + SVG) |
| [`results/per_class/`](results/per_class/) | Per-class numbers behind every table, with the new names and the original label |
| [`data/`](data/README.md) | 61 original result files, byte-identical to the experiment outputs (SHA-256 in `data/MANIFEST.csv`) |
| [`docs/`](docs/) | [METHOD](docs/METHOD.md), [RESULTS](docs/RESULTS.md), [PROVENANCE](docs/PROVENANCE.md) |
| [`examples/demo_synthetic.py`](examples/demo_synthetic.py) | 10-second CPU demo: compress a synthetic bank with every codec |
| [`scripts/`](scripts/) | `build_results.py` (tables + figures), `make_naming_doc.py`, `verify.py` |
| [`tests/`](tests/) | Parity with the original code, math properties, naming coverage, headline numbers |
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

Real images need `timm` + `torchvision` (`sc203/features.py`) and, in practice, a GPU; the datasets are not redistributed here.

## Authors and provenance

SC203 Research Team (APCS, VNU-HCM):

- **Truong Quang Bao Duong** (GitHub `baoduong2342007`) — method, Stage 0–9 experiments and the original code.
- `simble2k` — companion baseline replication (RTX 5050) and this presentation repository.
- `MikaelVo639` — team member (multi-backbone track, not included here).

This repository is a curated, renamed extract of [`baoduong2342007/sc203-subspace-compression`](https://github.com/baoduong2342007/sc203-subspace-compression) at commit `83e9a29`. The code in `sc203/` is copied from it function by function, and `tests/test_parity.py` proves byte-identical banks against the original implementation. See [docs/PROVENANCE.md](docs/PROVENANCE.md).
