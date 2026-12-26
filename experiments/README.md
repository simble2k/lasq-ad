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
| [`run_bits_rotations_dev27.py`](run_bits_rotations_dev27.py) | Dev-27 100%-train bit-width (2/3/4-bit) and orthogonal pre-rotation (DCT-II vs. Block-Hadamard-256 vs. 3-seed Haar) ablation runner (reproduces `bits_rotations_dev27.md`). |
| [`run_realiad_gptq4_vs_rtn4.py`](run_realiad_gptq4_vs_rtn4.py) | 30-class Real-IAD paired `Comp-LDCT-GPTQ4` vs. `Comp-LDCT-RTN4` vs. same-column FP32 oracle runner at 64 KiB and 16 KiB (reproduces `realiad_gptq4_vs_rtn4.md`). |
| [`benchmark_systems_t4.py`](benchmark_systems_t4.py) | Unified single-T4 inference, class-switch (including `RP-PCA-Tight-FP16` and QR on/off), decoded bank VRAM, and offline per-class build time/RAM profiler (reproduces `systems_benchmark_t4.md`). |
| [`run_gptq_optimality_dev27.py`](run_gptq_optimality_dev27.py) | Dev-27 100%-train stronger byte-matched RTN baselines, 10-pass exact coordinate descent, projected Hessian vs. full $C_s$, 16 KiB damping/off-diagonal/RTN controls, 16 KiB oracle-surpass spectral decomposition, and low-sample ($N \in \{10, 20, 50\}$) stability runner (reproduces `gptq_optimality_dev27.md`). |
| [`benchmark_cpu_multisku_systems.py`](benchmark_cpu_multisku_systems.py) | CPU 1T/4T codec & DINOv2-B/S forward latency, 1,000-SKU catalog resident footprint & rapid 200-class switching (CPU-4T and GPU), and CPU-4T pure offline encode cost benchmark (reproduces `systems_cpu_multisku.md`). |
| [`run_realiad_followup.py`](run_realiad_followup.py) | Follow-up 30-class Real-IAD runner covering `DINOv2-S/14` (full complement & 16 KiB), `DINOv2-B/14` stronger RTN + 2/3/4-bit at 16/64 KiB, and `DINOv2-G/14` 64 KiB RTN/oracle control (reproduces `realiad_followup.md`, Tracks 1–3; T4 x2 auto-parallel / T4 x1). |
| [`run_dinov2s_16k_dev27.py`](run_dinov2s_16k_dev27.py) | Dev-27 100%-train `DINOv2-S/14` 16 KiB & full-complement runner (`PCA-FP16`, `Comp-LDCT-GPTQ4` full/16 KiB, `PCA-LDCT-GPTQ4`, `Comp-LDCT-RTN4` 16 KiB, and 16 KiB FP32 oracle; reproduces `dinov2s_16k_dev27.md`; T4 x2 auto-parallel / T4 x1). |
| [`benchmark_table8_unified_systems.py`](benchmark_table8_unified_systems.py) | Unified Table 8 systems benchmark combining isolated-subprocess 1,000-SKU OS VmRSS scaling, CPU-4T offline encode cost, and single-run T4 GPU + CPU-4T latency/RAM/VRAM across DINOv2-B/S/G (reproduces `systems_unified_table8.md`). |
| [`run_local_subspace_lasq.py`](run_local_subspace_lasq.py) | Unified single-file Local-Subspace LASQ-AD runner (16–256 KiB, 4/3/2-bit) combining the shared local codec engine, Stage 1 Dev-27 87-arm sweep (`--stage dev27`), Stage 2 Real-IAD 6-shard 35-arm runner (`--stage realiad`), and Stage 3 shard merger & statistical evaluator (`--stage merge`; reproduces `local_subspace_lasq.md`). |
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

# 3b. Unified T4 systems & offline build benchmark (incl. RP-PCA-Tight-FP16 switch & QR cost)
python experiments/benchmark_systems_t4.py              # add --quick --mock-encoder for CPU dry-run

# 3c. Dev-27 bit-width (2/3/4-bit) & orthogonal rotation (DCT-II / Hadamard-256 / 3-seed Haar) ablation
python experiments/run_bits_rotations_dev27.py --dataset all

# 3d. 30-class Real-IAD paired GPTQ4 vs. RTN4 vs. FP32 oracle ablation at 64 KiB and 16 KiB
python experiments/run_realiad_gptq4_vs_rtn4.py

# 3e. Dev-27 stronger RTN, 10-pass CD, projected Hessian, 16 KiB oracle mechanism & low-N stability
python experiments/run_gptq_optimality_dev27.py

# 3f. CPU 1T/4T latency, 1,000-SKU catalog scaling & CPU-4T offline encode cost
python experiments/benchmark_cpu_multisku_systems.py    # add --quick --mock-encoder for fast dry-run

# 3g. Real-IAD 30-class DINOv2-S/14, DINOv2-B/14, and DINOv2-G/14 follow-up
python experiments/run_realiad_followup.py              # add --self-test for synthetic CPU check

# 3h. Dev-27 DINOv2-S/14 16 KiB and full-complement follow-up
python experiments/run_dinov2s_16k_dev27.py             # add --smoke-test for two classes only (needs the datasets)

# 3i. Unified Table 8 systems benchmark (isolated 1,000-SKU RSS, CPU-4T encode, T4 + CPU-4T latency)
python experiments/benchmark_table8_unified_systems.py  # add --quick --mock-encoder for fast dry-run

# 3j. Local-Subspace LASQ-AD unified runner (Dev-27 87 arms, Real-IAD 6-shard 35 arms, merge & stats)
python experiments/run_local_subspace_lasq.py --stage dev27
python experiments/run_local_subspace_lasq.py --stage realiad --shard 1
python experiments/run_local_subspace_lasq.py --stage merge shard1.zip ... --out-dir ./outputs/merged_realiad
python experiments/run_local_subspace_lasq.py --self-test  # synthetic D=768 CPU/GPU verification

# 4. Multi-model qualitative pool extraction (GPU) -> interactive HTML gallery & LNCS figures (CPU)
python experiments/extract_qualitative_pool.py --out-dir ./outputs/qualitative_pool
python scripts/build_qualitative_gallery.py --inputs ./outputs/qualitative_pool
python scripts/build_fig_qualitative.py --inputs assets/heatmaps/bundles/paper_qualitative_selected.npz --preset all
```

Fast checks on synthetic data, on CPU, without datasets or backbone weights (under 2 minutes each):

- `--smoke-test`: `run_ablation_100pct`, `run_subspacead_g`, `run_subspacead_g_dev27`, `run_subspacead_g_realiad`, `benchmark_latency_vram`.
- `--self-test`: `run_gptq_optimality_dev27`, `run_realiad_followup`, `run_local_subspace_lasq`.
- `--quick --mock-encoder`: `benchmark_systems_t4`, `benchmark_cpu_multisku_systems`, `benchmark_table8_unified_systems`.

In the other runners that have it, `--smoke-test` processes one or two real classes, so it needs the datasets and a GPU.
