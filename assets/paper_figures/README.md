# Quantitative Paper Figures (Springer LNCS)

This directory contains the publication-ready Springer LNCS (`\textwidth = 12.2 cm`, 300 DPI vector PDF + PNG) quantitative figures generated directly from [`../../results/tables/`](../../results/tables/README.md) by [`../../scripts/build_paper_plots.py`](../../scripts/build_paper_plots.py). They are stored separately from `results/figures/` so `scripts/build_results.py --check` stays strictly deterministic.

For qualitative anomaly heatmaps and dataset mosaics, see [`../heatmaps/README.md`](../heatmaps/README.md).

---

## 1. Figure Inventory & Paper Mapping

| File (`.png` / `.pdf`) | Paper Section & Label | Source Table | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **[`fig_paper_tradeoff.png`](fig_paper_tradeoff.png)** ([PDF](fig_paper_tradeoff.pdf)) | **Sec. 4.4** (`\label{fig:tradeoff}`) | `sota_lowmem_comparison.csv` | **(a)** Real-IAD (30 classes) `AUPRO@5%` vs. per-class memory: `LASQ-AD (64 KiB)` sits at the upper-left Pareto frontier (89.2%), trailing only the 92× larger `SubspaceAD-G` (5.9 MiB/class). **(b)** Total memory `Total(n) = Shared + n × PerClass` for `n = 1` to `5,000` classes: small-backbone methods (`STFPM-MobileNetV2`, `PatchCore-Lite`) use less total memory for small `n` (< ~139 classes vs. STFPM), whereas `LASQ-AD` scales flattest for multi-SKU deployment. |
| **[`fig_paper_budget.png`](fig_paper_budget.png)** ([PDF](fig_paper_budget.pdf)) | **Sec. 4.5** (`\label{fig:budget}`) | `benchmark_100pct_results.csv` | **100%-train Dev-27** rate–quality curve (`16, 32, 64, 128 KiB`, full `158.9 KiB`): `LASQ-AD` matches the unquantized **FP32 oracle** (same columns) at 64 KiB (84.4% vs. 84.4%), showing that 4-bit DCT+GPTQ introduces virtually zero quantization loss while outperforming `Comp-INT8` and `PCA-LDCT-GPTQ4` at ≤ 64 KiB. |
| **[`fig_paper_subspacead_g.png`](fig_paper_subspacead_g.png)** ([PDF](fig_paper_subspacead_g.pdf)) | **Sec. 4.6 / Q5** (`\label{sec:codec-vitg}`) | `subspacead_g_compression.csv` | Applying the **LASQ-AD** codec (`Comp-LDCT-GPTQ4`) directly to **SubspaceAD-G** (`ViT-g/14`, `672` px) across **(a) Real-IAD (30 classes)** and **(b) Dev-27 (27 classes)**: compressing `SubspaceAD-G` by **23×** (from `5.7 MiB` FP32 to `256 KiB`) preserves accuracy within `0.14 pp` (`91.3%` vs. `91.4%` on Real-IAD; `85.4%` vs. `85.6%` on Dev-27). Visually proves that the ~2.2 pp gap between `LASQ-AD` (DINOv2-B) and `SubspaceAD-G` (ViT-g) comes from the **backbone**, not from DCT+GPTQ compression. |
| **[`fig_paper_realiad_per_class.png`](fig_paper_realiad_per_class.png)** ([PDF](fig_paper_realiad_per_class.pdf)) | **Sec. 4.4 / Appendix** (30-class breakdown) | `data/sota_lowmem/sota_lowmem_per_class.csv` | Per-class `AUPRO@5%` horizontal dot plot across all **30 Real-IAD categories** comparing 5 representative methods (`LASQ-AD (64 KiB)`, `SubspaceAD-G`, `AnomalyDINO-S`, `PatchCore WRN50 1%`, `STFPM-MobileNetV2`), sorted by `LASQ-AD` score. Shows transparently where `LASQ-AD` matches/beats `SubspaceAD-G` (e.g., `porcelain doll`, `toothbrush`, `eraser`) and where the larger `ViT-g` backbone pulls ahead (e.g., `regulator`, `pcb`). |
| **[`fig_paper_latency_vram.png`](fig_paper_latency_vram.png)** ([PDF](fig_paper_latency_vram.pdf)) | **Sec. 4.4** (Runtime & VRAM) | `latency_vram_same_gpu.csv` | Controlled single-device **Tesla T4** (`batch = 1`) profiling: **(a)** median (`p50`) per-image **scoring** and **class-switch** latency (ms) showing that `LASQ-AD` cuts scoring time by >2× vs. uncompressed `PCA-FP16` (`1.31` vs. `2.89 ms`) and cuts `SubspaceAD-G` scoring by >3× (`1.61` vs. `5.17 ms`); **(b)** peak GPU VRAM (`225 MiB` for `LASQ-AD` DINOv2-B vs. `1,746 MiB` for `SubspaceAD-G`). |

---

## 2. Notation & Legend

- **AUPRO@5% (%)**: Area under the per-region overlap curve integrated up to 5% false-positive rate (higher is better).
- **`LASQ-AD (64 KiB)`**: Proposed codec `Comp-LDCT-GPTQ4` ★ (orthogonal complement, left DCT, Hessian-guided 4-bit GPTQ, load-time QR).
- **`Comp-INT8 (control)`**: Higher-budget 8-bit complement quantization control (no rotation, no GPTQ).
- **`PCA-LDCT-GPTQ4`**: Ablation storing the principal subspace instead of the orthogonal complement at the same byte budget.
- **`FP32 oracle (same columns)`**: Unquantized FP32 subspace keeping the exact same column count as `LASQ-AD` at each budget, separating column-truncation loss from 4-bit quantization loss.
- **`SubG FP32 (5.7 MiB)`**: Uncompressed `SubspaceAD-G` (`DINOv2-G/14`, 672 px, FP32) reference line.
- **`~139 cls` marker**: Crossover class count `n` where `LASQ-AD` (124.6 MiB shared + 64 KiB/class) becomes smaller in total memory than `STFPM-MobileNetV2` (0.95 MiB shared + 972 KiB/class).
- **Scoring `p50` vs. Class-switch `p50` (ms)**: Median per-image anomaly-map scoring time (excluding shared backbone forward pass) and median time to load/re-orthonormalise a new product class bank onto the GPU on a single Tesla T4 (`batch = 1`).
- **Peak GPU VRAM (MiB)**: Maximum GPU memory allocated during inference (backbone weights + activations + active class bank).

---

## 3. Reproducing on CPU

```bash
python scripts/build_paper_plots.py --out-dir assets/paper_figures
```
