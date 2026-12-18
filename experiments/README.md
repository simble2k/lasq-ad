# Reproducible GPU Experiment Suite

Platform-agnostic experiment runners that reproduce the 100%-train ablation study, the 57-class `SubspaceAD-G` compression benchmark (MVTec AD, VisA, and Real-IAD), and the controlled single-device latency / peak VRAM measurements reported in [`../results/tables/`](../results/tables/README.md).

## Layout

| Path | Role |
| :--- | :--- |
| [`streaming_pca.py`](streaming_pca.py) | Exact single-pass `float64` online covariance accumulator (Chan's parallel merge) for constant-RAM PCA fitting. |
| [`baselines.py`](baselines.py) | Covariance-exact same-feature baselines (`RP-PCA-Tight-FP16`, `Mahalanobis-LW`, `DiagGauss-LW`, `MeanOnly`). |
| [`datasets/mvtec_visa.py`](datasets/mvtec_visa.py) | Official 100%-train full-frame loaders for MVTec AD (15 classes, 3,629 train images) and VisA (12 classes, 8,659 train images). |
| [`datasets/realiad.py`](datasets/realiad.py) | Disk-safe per-category streaming loader for Real-IAD (30 classes, all 5 views, 36,465 train / 114,585 test images). |
| [`run_ablation_100pct.py`](run_ablation_100pct.py) | Complete 100%-train full-frame ablation and baseline suite on Dev-27 (reproduces `benchmark_100pct_results.md` and `benchmark_100pct_ablations.md`). |
| [`run_subspacead_g.py`](run_subspacead_g.py) | Unified CLI entrypoint for compressing `SubspaceAD-G` (`DINOv2-G/14`, 672 px, blocks 22–28) across MVTec AD, VisA, and Real-IAD (reproduces `subspacead_g_compression.md`). |
| [`run_subspacead_g_dev27.py`](run_subspacead_g_dev27.py) | `SubspaceAD-G` compression runner for MVTec AD + VisA (20 arms, paired image-cluster bootstrap). |
| [`run_subspacead_g_realiad.py`](run_subspacead_g_realiad.py) | `SubspaceAD-G` compression runner for Real-IAD (12 arms, `float16` memmap exact-histogram evaluation, `< 2.5 GB` peak RAM). |
| [`evaluate_realiad_subspacead_g.py`](evaluate_realiad_subspacead_g.py) | Consolidates Real-IAD class checkpoints and runs class-level bootstrap + Wilcoxon signed-rank + Holm tests. |
| [`benchmark_latency_vram.py`](benchmark_latency_vram.py) | Controlled single-device end-to-end latency, class-switch, and peak VRAM profiler (reproduces `latency_vram_same_gpu.md`). |
| [`extract_heatmaps.py`](extract_heatmaps.py) | Extracts 2-model (`PCA-FP16` vs. `Comp-LDCT-GPTQ4`) 256×256 qualitative bundles for 11 selected classes. |
| [`extract_qualitative_pool.py`](extract_qualitative_pool.py) | Extracts the full 26-class × 8-slot multi-model qualitative pool (6 DINOv2-B codecs + `PatchCore-Edge` + Stage 2 `SubspaceAD-G` on 8 flagship classes). |

## Commands

Run from the repository root (requires `pip install -e ".[features]"` plus `huggingface_hub` for Real-IAD):

```bash
# 1. 100%-train full-frame ablation & baseline suite (MVTec AD + VisA)
python -m experiments.run_ablation_100pct --out-dir ./outputs/ablation_100pct

# 2. Compressing SubspaceAD-G across all 57 classes (MVTec AD + VisA + Real-IAD)
python -m experiments.run_subspacead_g --dataset all --out-dir ./outputs/subspacead_g

# 3. Single-device end-to-end latency & peak VRAM benchmark (100 images, batch = 1)
python -m experiments.benchmark_latency_vram --out-dir ./outputs/latency_vram

# 4. Multi-model qualitative pool extraction (GPU) -> interactive HTML gallery & LNCS figures (CPU)
python experiments/extract_qualitative_pool.py --out-dir ./outputs/qualitative_pool
python scripts/build_qualitative_gallery.py --inputs ./outputs/qualitative_pool
python scripts/build_fig_qualitative.py --inputs assets/heatmaps/bundles/paper_qualitative_selected.npz --preset all
```

Every runner also supports `--smoke-test` for fast synthetic CPU verification without downloading datasets or backbone weights.
