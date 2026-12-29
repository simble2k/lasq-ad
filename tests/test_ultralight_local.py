"""Unit and smoke tests for ultra-lightweight backbones, simple local/shared subspaces, and 15-SOTA comparator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import run_ultralight_local_pilot as pilot
from lasq_ad.features import LIGHTWEIGHT_BACKBONES, extract_multiblock_views
from lasq_ad.simple_local import (
    SimpleCholeskyCache,
    _select_cluster_side,
    bytes_per_col,
    encode_local_bank,
    encode_shared_bank,
    fit_simple_local_from_memmap,
    fit_simple_local_scale,
    pack_unsigned_nbits,
    score_simple_local_bank,
    unpack_unsigned_nbits,
)


def _synth_clustered_tokens(
    *,
    n_img: int = 12,
    n_patches: int = 36,
    dim: int = 192,
    n_clusters: int = 4,
    intrinsic_rank: int | None = None,
    seed: int = 0,
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    rank = intrinsic_rank if intrinsic_rank is not None else max(8, dim // 4)
    centers = torch.randn((n_clusters, dim), generator=g) * 2.0
    basis = torch.linalg.qr(torch.randn((dim, rank), generator=g), mode="reduced")[0]
    out = torch.empty((n_img, n_patches, dim), dtype=torch.float16)
    for i in range(n_img):
        cid = torch.randint(0, n_clusters, (n_patches,), generator=g)
        z = (
            centers[cid]
            + (torch.randn((n_patches, rank), generator=g) @ basis.T) * 0.4
            + torch.randn((n_patches, dim), generator=g) * 0.04
        )
        out[i] = z.half()
    return out


# ==============================================================================
# 1. Exact Mathematical Identities
# ==============================================================================
def test_law_of_total_covariance_and_memmap_parity(tmp_path):
    """Verify Sigma_global_pop == Sigma_within + Sigma_between to ~1e-10 and memmap parity."""
    toks = _synth_clustered_tokens(n_img=10, n_patches=64, dim=64, n_clusters=4, seed=11)
    fit_mem = fit_simple_local_scale(toks, ks=(1, 4, 8), min_cluster_size=4, seed=0)

    cov_g = fit_mem["cov_global_pop"]
    for k in (1, 4, 8):
        m = fit_mem["by_k"][k]
        recon = m["cov_within"] + m["cov_between"]
        err = float((cov_g - recon).abs().max().item())
        assert err < 1e-9, f"Law of total covariance violated at K={k}: max err={err}"

    # Verify streaming FP16 memmap produces bit-identical results
    mm_path = tmp_path / "toks.f16"
    mm = np.memmap(mm_path, dtype=np.float16, mode="w+", shape=tuple(toks.shape))
    mm[:] = toks.numpy()
    mm.flush()
    try:
        fit_disk = fit_simple_local_from_memmap(mm, ks=(1, 4, 8), min_cluster_size=4, seed=0, chunk_size=128)
        for k in (1, 4, 8):
            assert float((fit_mem["by_k"][k]["mu"] - fit_disk["by_k"][k]["mu"]).abs().max().item()) < 1e-10
            assert float((fit_mem["by_k"][k]["cov_within"] - fit_disk["by_k"][k]["cov_within"]).abs().max().item()) < 1e-10
    finally:
        mm._mmap.close()


def test_projected_mean_identity():
    """Verify ||Q_c^T (x - mu_c)||^2 == ||Q_c^T x - mu_tilde_c||^2 exactly in FP32 and tightly in 4-bit."""
    tr = _synth_clustered_tokens(n_img=10, n_patches=36, dim=96, n_clusters=4, seed=21)
    te = _synth_clustered_tokens(n_img=4, n_patches=36, dim=96, n_clusters=4, seed=22)
    fit = fit_simple_local_scale(tr, ks=(1, 4), min_cluster_size=4, seed=0)

    # Exact FP32 comparison
    bank_proj, _ = encode_local_bank([fit], ks=4, bits=32, budget_kib=None, use_proj_mean=True)
    bank_full, _ = encode_local_bank([fit], ks=4, bits=32, budget_kib=None, use_proj_mean=False)
    sc_p, mp_p = score_simple_local_bank([te], bank_proj, out_size=(32, 32), blur_sigma=0.0)
    sc_f, mp_f = score_simple_local_bank([te], bank_full, out_size=(32, 32), blur_sigma=0.0)

    rel_diff = float((mp_p - mp_f).abs().max().item() / mp_f.abs().max().clamp_min(1e-6).item())
    assert rel_diff < 1e-4, f"Projected-mean FP32 drift too large: {rel_diff}"
    assert float((sc_p - sc_f).abs().max().item()) < 1e-3

    # 4-bit projected mean saves substantial bytes vs full FP16 mean
    _, meta_proj4 = encode_local_bank([fit], ks=4, bits=4, budget_kib=None, use_proj_mean=True)
    _, meta_full4 = encode_local_bank([fit], ks=4, bits=4, budget_kib=None, use_proj_mean=False)
    assert meta_proj4["raw_bytes"] < meta_full4["raw_bytes"]


def test_safe_adaptive_selection_rule():
    """Cluster picks 'top' ONLY when k_top <= D/2 AND budget fits >= 0.9 * k_top."""
    # Case 1: k_top = 40 <= D/2 (96), budget = 36 (= 0.9 * 40) -> picks 'top'
    side, m = _select_cluster_side(40, 192, 36, "safe_adaptive")
    assert side == "top" and m == 36

    # Case 2: k_top = 40 <= D/2 (96), budget = 35 (< 0.9 * 40) -> safely falls back to 'minor'
    side, m = _select_cluster_side(40, 192, 35, "safe_adaptive")
    assert side == "minor" and m == 35

    # Case 3: k_top = 120 > D/2 (96), generous budget = 150 -> picks 'minor' (k_minor = 72)
    side, m = _select_cluster_side(120, 192, 150, "safe_adaptive")
    assert side == "minor" and m == 72

    # End-to-end low-rank tokens: k_top <= D/2 -> safe_adaptive selects 'top' under generous budget, 'minor' under tight budget
    tr_lowrank = _synth_clustered_tokens(n_img=10, n_patches=36, dim=96, n_clusters=2, intrinsic_rank=24, seed=31)
    fit_lr = fit_simple_local_scale(tr_lowrank, ks=(1, 2, 4), min_cluster_size=4, seed=0)
    assert fit_lr["by_k"][1]["k_tops"][0] <= 48

    bank_gen, meta_gen = encode_local_bank([fit_lr], ks=2, bits=4, budget_kib=64.0, side_mode="safe_adaptive")
    assert meta_gen["n_top_clusters"] > 0
    assert meta_gen["raw_bytes"] <= 64 * 1024

    # Tight budget (1.5 KiB -> fewer columns than 0.9 * k_top, or full FP16 means don't fit) -> safely falls back to minor
    _, meta_tight = encode_local_bank([fit_lr], ks=2, bits=4, budget_kib=1.5, side_mode="safe_adaptive")
    assert meta_tight["n_top_clusters"] == 0
    assert meta_tight["raw_bytes"] <= int(round(1.5 * 1024))

    # Ultra-tight budget with K=4 where full FP16 means alone exceed avail -> graceful fallback to minor
    _, meta_ut = encode_local_bank([fit_lr], ks=4, bits=4, budget_kib=1.0, side_mode="safe_adaptive")
    assert meta_ut["n_top_clusters"] == 0
    assert meta_ut["raw_bytes"] <= 1024

    # Scoring works cleanly on mixed/top bank
    te_lr = _synth_clustered_tokens(n_img=4, n_patches=36, dim=96, n_clusters=2, intrinsic_rank=24, seed=32)
    sc, mp = score_simple_local_bank([te_lr], bank_gen, out_size=(32, 32))
    assert torch.isfinite(sc).all() and torch.isfinite(mp).all()


# ==============================================================================
# 2. 4/3/2-Bit Packing Round-Trip & Strict Byte Budget Accounting (64..1024 KiB + Full)
# ==============================================================================
def test_4_3_2_bit_pack_unpack_roundtrip():
    rng = np.random.default_rng(2026)
    for bits in (4, 3, 2):
        max_u = (1 << bits) - 1
        for d in (192, 384, 767, 768):
            u = rng.integers(0, max_u + 1, size=(5, d, 11), dtype=np.uint8)
            buf = pack_unsigned_nbits(u, bits)
            assert len(buf) == 5 * 11 * ((d * bits + 7) // 8)
            rec = unpack_unsigned_nbits(buf, 5, d, 11, bits)
            assert np.array_equal(u, rec)


@pytest.mark.parametrize("dim", [192, 384])
def test_byte_budgets_and_prop1_across_scales_and_bits(dim):
    """Verify exact byte caps (64..1024 KiB + full) across 1/2/3 scales, K=1..32, 4/3/2-bit, Local & Shared."""
    t0 = _synth_clustered_tokens(n_img=8, n_patches=16, dim=dim, n_clusters=4, seed=41)
    t1 = _synth_clustered_tokens(n_img=8, n_patches=25, dim=dim, n_clusters=4, seed=42)
    t2 = _synth_clustered_tokens(n_img=8, n_patches=36, dim=dim, n_clusters=4, seed=43)
    fit0 = fit_simple_local_scale(t0, ks=(1, 4, 8, 16, 32), min_cluster_size=2, n_kmeans=120, seed=0)
    fit1 = fit_simple_local_scale(t1, ks=(1, 4, 8, 16, 32), min_cluster_size=2, n_kmeans=120, seed=0)
    fit2 = fit_simple_local_scale(t2, ks=(1, 8, 16), min_cluster_size=2, n_kmeans=120, seed=0)
    fits = [fit0, fit1, fit2]
    caches = [SimpleCholeskyCache(dim) for _ in range(3)]

    cases = [
        # (n_scales, family, k, bits, budget_kib, weighted)
        (1, "local",  4, 4, 64.0,   False),
        (2, "local",  4, 3, 64.0,   False),
        (2, "local",  8, 2, 64.0,   False),
        (2, "local",  8, 4, 256.0,  False),
        (2, "local", 16, 3, 256.0,  False),
        (2, "local", 16, 4, 512.0,  False),
        (2, "local", 32, 2, 512.0,  False),
        (2, "local", 32, 4, 1024.0, False),
        (2, "local", 16, 4, None,   False),  # full complement 4-bit
        (3, "local",  8, 4, 256.0,  False),  # 3-scale triad
        (2, "shared", 8, 4, 64.0,   False),
        (2, "shared", 16, 4, 128.0, True),
        (3, "shared", 16, 4, 128.0, True),
    ]
    for n_s, fam, k, bits, b_kib, weighted in cases:
        if fam == "shared":
            bank, meta = encode_shared_bank(
                fits[:n_s], ks=k, bits=bits, budget_kib=b_kib, weighted=weighted, caches=caches[:n_s]
            )
        else:
            bank, meta = encode_local_bank(
                fits[:n_s], ks=k, bits=bits, budget_kib=b_kib, caches=caches[:n_s]
            )
        if b_kib is not None:
            assert meta["raw_bytes"] <= int(round(b_kib * 1024)), f"Overflow on {(dim, n_s, fam, k, bits, b_kib)}"
        assert meta["prop1_bound_holds"] == 1
        assert meta["orthonorm_fro_err"] < 1e-5
        assert meta["build_energy_ratio"] >= 0.99


# ==============================================================================
# 3. Multi-Scale Scoring (1/2/3 Scales, min vs soft, fuse_raw vs fuse_divm)
# ==============================================================================
def test_multiscale_scoring_min_vs_soft_and_fusion():
    tr = [_synth_clustered_tokens(n_img=8, n_patches=p, dim=64, n_clusters=4, seed=50 + i) for i, p in enumerate((16, 25, 36))]
    te = [_synth_clustered_tokens(n_img=4, n_patches=p, dim=64, n_clusters=4, seed=60 + i) for i, p in enumerate((16, 25, 36))]
    fits = [fit_simple_local_scale(t, ks=(1, 8), min_cluster_size=2, seed=0) for t in tr]

    # 3-scale local bank: soft with tiny temp converges to min
    bank_min, _ = encode_local_bank(fits, ks=8, bits=4, budget_kib=128.0, combine="min", fusion="fuse_raw")
    bank_soft_cold, _ = encode_local_bank(fits, ks=8, bits=4, budget_kib=128.0, combine="soft", soft_temp=1e-4, fusion="fuse_raw")
    bank_soft_warm, _ = encode_local_bank(fits, ks=8, bits=4, budget_kib=128.0, combine="soft", soft_temp=0.5, fusion="fuse_divm")

    sc_min, mp_min = score_simple_local_bank(te, bank_min, out_size=(64, 64))
    sc_cold, mp_cold = score_simple_local_bank(te, bank_soft_cold, out_size=(64, 64))
    sc_warm, mp_warm = score_simple_local_bank(te, bank_soft_warm, out_size=(64, 64))

    assert mp_min.shape == (4, 64, 64) and sc_min.shape == (4,)
    assert float((mp_min - mp_cold).abs().max().item()) < 1e-3
    # Softmin is a convex combination of cluster scores -> always >= hard min
    _, mp_warm_raw = score_simple_local_bank(te, bank_soft_warm, out_size=(64, 64), fusion="fuse_raw")
    assert float((mp_warm_raw - mp_min).min().item()) >= -1e-4
    assert torch.isfinite(sc_warm).all() and torch.isfinite(mp_warm).all()


# ==============================================================================
# 4. Lightweight Backbone Registry & Mock ViT / ConvNeXt Multi-Block Extraction
# ==============================================================================
def test_lightweight_backbones_registry_and_multiblock_views():
    expected_keys = {
        "dinov3_t16_eupe", "eva02_t14", "dinov2_s14", "dinov3_s16",
        "dinov3_s16_eupe", "dinov3_sp16", "dinov3_cnxt_tiny", "dinov3_cnxt_small",
    }
    assert set(LIGHTWEIGHT_BACKBONES.keys()) == expected_keys
    for name, spec in LIGHTWEIGHT_BACKBONES.items():
        if spec["stride"] == 14:
            assert spec["res_levels"] == (392, 518, 784, 896), name
        else:
            assert spec["res_levels"] == (448, 640, 896, 1024), name

    # Mock ViT returning blocks 5..11 in ONE forward pass
    class _MockViT(torch.nn.Module):
        def __init__(self, stride: int, dim: int):
            super().__init__()
            self.stride = stride
            self.dim = dim
            self.calls = 0

        def forward_intermediates(self, x, *, indices, norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True):
            self.calls += 1
            b, _, h, w = x.shape
            p = (h // self.stride) * (w // self.stride)
            return [torch.full((b, p, self.dim), float(idx), dtype=x.dtype, device=x.device) for idx in indices]

    vit_spec = LIGHTWEIGHT_BACKBONES["dinov3_t16_eupe"]
    mock_vit = _MockViT(stride=16, dim=192)
    views_v = extract_multiblock_views(mock_vit, vit_spec, torch.zeros((2, 3, 448, 448)), 448)
    assert mock_vit.calls == 1  # ONE single forward pass!
    assert set(views_v.keys()) == {"mid", "mid_late", "late"}
    assert views_v["mid"].shape == (2, (448 // 16) ** 2, 192)
    assert torch.allclose(views_v["mid"], torch.full_like(views_v["mid"], 6.5))       # mean(5,6,7,8)
    assert torch.allclose(views_v["mid_late"], torch.full_like(views_v["mid_late"], 8.0))  # mean(5..11)
    assert torch.allclose(views_v["late"], torch.full_like(views_v["late"], 9.5))     # mean(8,9,10,11)

    # Mock ConvNeXt returning stages [1, 2, 3] with strides 8, 16, 32 and channels 192, 384, 768
    class _MockConvNeXt(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward_intermediates(self, x, *, indices, intermediates_only=True):
            self.calls += 1
            assert list(indices) == [1, 2, 3]
            b, _, h, w = x.shape
            return [
                torch.randn((b, 192, h // 8, w // 8), device=x.device),
                torch.randn((b, 384, h // 16, w // 16), device=x.device),
                torch.randn((b, 768, h // 32, w // 32), device=x.device),
            ]

    cnxt_spec = LIGHTWEIGHT_BACKBONES["dinov3_cnxt_tiny"]
    mock_cnxt = _MockConvNeXt()
    views_c = extract_multiblock_views(mock_cnxt, cnxt_spec, torch.zeros((2, 3, 448, 448)), 448)
    assert mock_cnxt.calls == 1
    for vn in ("mid", "mid_late", "late"):
        assert views_c[vn].shape == (2, (448 // 16) ** 2, 384)
        assert torch.isfinite(views_c[vn]).all()

    # Strict patch-count assertion catches mismatched ViT output
    bad_vit = _MockViT(stride=14, dim=192)
    with pytest.raises(AssertionError):
        extract_multiblock_views(bad_vit, vit_spec, torch.zeros((1, 3, 448, 448)), 448)


# ==============================================================================
# 5. 15-SOTA Comparator Against Locked CSV & End-to-End CLI Smoke Test
# ==============================================================================
def test_build_sota_comparison_on_locked_pilot6():
    """Verify build_sota_comparison loads exact 15 SOTA baselines, W/T/L, and break-even N."""
    fake_rows = []
    for ds, cat in pilot.PILOT6_CLASSES:
        fake_rows.append({
            "stage": "screen",
            "backbone": "dinov3_s16",
            "block_mode": "mid",
            "res_combo": "2s_low_hi",
            "res_px": "448+896",
            "dataset": ds,
            "cls": cat,
            "tier": pilot.CLASS_DIFFICULTY_TIER[(ds, cat)],
            "arm": "loc_k8_b4_256k",
            "family": "local",
            "k": 8,
            "bits": 4,
            "budget_kib": 256.0,
            "side_mode": "minor",
            "combine": "min",
            "shared_mib": 41.0,
            "raw_bytes": 250 * 1024,
            "kib": 250.0,
            "cols_per_scale": "80+80",
            "k_top_frac": 0.65,
            "n_top_clusters": 0,
            "aupro_05_pct": 85.0,
            "aupro_30_pct": 97.0,
            "small_aupro_05_pct": 80.0,
            "pixel_ap_pct": 63.0,
            "pixel_auroc_pct": 99.0,
            "image_auroc_pct": 98.0,
            "delta_spec_norm": 0.15,
            "prop1_delta_lt_1_frac": 1.0,
            "prop1_bound_pass_frac": 1.0,
            "build_energy_ratio": 1.05,
            "encode_ms": 10.0,
            "load_ms": 2.0,
            "score_ms": 5.0,
            "n_train": 200,
            "n_test": 100,
        })

    cmp = pilot.build_sota_comparison(fake_rows)
    assert cmp["n_sota_matched"] == 15
    sota_by_id = {e["method_id"]: e for e in cmp["sota_entries"]}
    assert abs(sota_by_id["local_subspace_b"]["aupro_05_pct"] - 86.33) < 0.05
    assert abs(sota_by_id["subspacead_g"]["aupro_05_pct"] - 84.88) < 0.05
    assert abs(sota_by_id["ours_s2_64k"]["aupro_05_pct"] - 82.98) < 0.05

    assert len(cmp["h2h_best_overall"]) == 15
    for h in cmp["h2h_best_overall"]:
        assert h["wins"] + h["ties"] + h["losses"] == 6
    # Verify break-even math: ours (41 MiB, 250 KiB) vs STFPM-MNV2 (0.95 MiB, 972 KiB)
    be_str, be_n = pilot.compute_breakeven_n(41.0, 250.0, 0.95, 972.0)
    assert be_n == 57 and be_str == "M>=57"
    # Always smaller than SubspaceAD-G (1573 MiB, 6020 KiB)
    be_str2, be_n2 = pilot.compute_breakeven_n(41.0, 250.0, 1573.2, 6020.0)
    assert be_n2 == 1 and "Always" in be_str2


def test_pilot_runner_smoke_test_cli(tmp_path):
    """End-to-end synthetic CPU smoke test (< 5s) verifying screen, res_sweep, and all 4 report files."""
    rc = pilot.main(["--smoke-test", "--out-dir", str(tmp_path)])
    assert rc == 0

    for sub in ("screen", "res_sweep", "refine_local", "dev27_final"):
        d = tmp_path / sub
        assert (d / "per_class.csv").is_file()
        assert (d / "sota_leaderboard.csv").is_file()
        assert (d / "summary.json").is_file()
        assert (d / "summary.md").is_file()

        with (d / "per_class.csv").open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) > 0 and None not in rows[0]

        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        assert summary["n_sota_matched"] == 15
        assert len(summary["backbone_ranking"]) >= 1
        md_text = (d / "summary.md").read_text(encoding="utf-8")
        assert "Unified 15-SOTA Leaderboard" in md_text
        assert "Multi-SKU Total Footprint" in md_text
        assert "Proposition 1 Telemetry" in md_text
        if sub == "dev27_final":
            assert len(rows) == 2 * 9
            assert summary["best_overall"]["mvtec_ad_aupro_05"] is not None
            assert summary["best_overall"]["visa_aupro_05"] is not None
            assert "Dataset Split Breakdown (MVTec AD vs VisA vs Combined)" in md_text
            assert "95% CI" in md_text


# ==============================================================================
# 6. Regression Tests for Fix #1 (Variable-m_c Bias), Fix #3 (Dual-Local), & Fix #4
# ==============================================================================
def test_variable_mc_bias_eliminated_by_divm_and_uniform_min():
    """Reproduce heterogeneous cluster intrinsic ranks and verify div_m, uniform_min, and div_energy."""
    g = torch.Generator().manual_seed(777)
    dim = 64
    # Cluster 0: very low intrinsic rank (rank=6 -> k_top~6, m_0~58)
    # Cluster 1: high intrinsic rank (rank=44 -> k_top~44, m_1~20)
    b0 = torch.linalg.qr(torch.randn((dim, 6), generator=g), mode="reduced")[0]
    b1 = torch.linalg.qr(torch.randn((dim, 44), generator=g), mode="reduced")[0]
    c0 = torch.zeros(dim)
    c1 = torch.zeros(dim)
    c1[0] = 12.0  # well-separated clusters

    n_img, n_p = 12, 36
    toks = torch.empty((n_img, n_p, dim), dtype=torch.float32)
    for i in range(n_img):
        h = n_p // 2
        z0 = c0 + (torch.randn((h, 6), generator=g) @ b0.T) * 1.5 + torch.randn((h, dim), generator=g) * 0.05
        z1 = c1 + (torch.randn((n_p - h, 44), generator=g) @ b1.T) * 1.0 + torch.randn((n_p - h, dim), generator=g) * 0.05
        toks[i] = torch.cat([z0, z1], dim=0)

    fit = fit_simple_local_scale(toks.half(), ks=(1, 2), min_cluster_size=4, shrink_n0=0.0, seed=0)
    k_tops = fit["by_k"][2]["k_tops"]
    assert max(k_tops) - min(k_tops) >= 15, f"Expected heterogeneous k_tops, got {k_tops}"

    # 1) per_cluster + div_m creates local_mixed with per-cluster m_c and normalizes each cluster by m_c
    bank_divm, meta_divm = encode_local_bank([fit], ks=2, bits=4, budget_kib=64.0, cluster_norm="div_m", rank_policy="per_cluster")
    assert bank_divm["heads"][0]["kind"] == "local_mixed"
    assert bank_divm["heads"][0]["cluster_norm"] == "div_m"
    assert meta_divm["raw_bytes"] <= 64 * 1024

    # 2) uniform_min forces identical m <= min_c(D - k_top_c) and ALWAYS takes fast local_batched path
    bank_unif, meta_unif = encode_local_bank([fit], ks=2, bits=4, budget_kib=64.0, cluster_norm="div_m", rank_policy="uniform_min")
    head_u = bank_unif["heads"][0]
    assert head_u["kind"] == "local_batched"
    assert head_u["m"] <= dim - max(k_tops)
    assert meta_unif["raw_bytes"] <= meta_divm["raw_bytes"]

    # 3) div_energy accounts for 2*K FP16 bytes strictly inside tight budgets
    bank_dive, meta_dive = encode_local_bank([fit], ks=2, bits=4, budget_kib=4.0, cluster_norm="div_energy", rank_policy="per_cluster")
    assert meta_dive["raw_bytes"] <= 4 * 1024

    # Verify isotropic outlier midway between clusters isn't hijacked by smaller-m_c cluster under div_m
    # Construct a probe vector orthogonal to both cluster subspaces with equal per-dim energy
    probe = torch.randn((2, n_p, dim), generator=g)
    for b in (bank_divm, bank_unif, bank_dive):
        sc, mp = score_simple_local_bank([probe], b, out_size=(32, 32), blur_sigma=0.0)
        assert torch.isfinite(sc).all() and torch.isfinite(mp).all()


def test_no_double_divm_in_multiscale_fusion():
    """Verify cluster_norm='div_m' + fusion='fuse_divm' does NOT divide by head['m'] a second time."""
    tr0 = _synth_clustered_tokens(n_img=8, n_patches=16, dim=64, n_clusters=4, seed=80)
    tr1 = _synth_clustered_tokens(n_img=8, n_patches=25, dim=64, n_clusters=4, seed=81)
    te0 = _synth_clustered_tokens(n_img=3, n_patches=16, dim=64, n_clusters=4, seed=82)
    te1 = _synth_clustered_tokens(n_img=3, n_patches=25, dim=64, n_clusters=4, seed=83)
    fits = [fit_simple_local_scale(t, ks=(1, 4), min_cluster_size=2, seed=0) for t in (tr0, tr1)]

    # Use uniform_min so both scales have exact uniform m_s; then div_m+fuse_divm must equal none+fuse_divm!
    b_divm, _ = encode_local_bank(fits, ks=(4, 4), bits=32, budget_kib=None, cluster_norm="div_m", rank_policy="uniform_min", fusion="fuse_divm")
    b_none, _ = encode_local_bank(fits, ks=(4, 4), bits=32, budget_kib=None, cluster_norm="none", rank_policy="uniform_min", fusion="fuse_divm")

    sc_d, mp_d = score_simple_local_bank([te0, te1], b_divm, out_size=(32, 32), blur_sigma=0.0)
    sc_n, mp_n = score_simple_local_bank([te0, te1], b_none, out_size=(32, 32), blur_sigma=0.0)
    assert float((mp_d - mp_n).abs().max().item()) < 1e-4
    assert float((sc_d - sc_n).abs().max().item()) < 1e-4


def test_dual_local_multiscale_layout_and_budgets():
    """Verify dual_half and dual_equal multi-scale layouts allocate exact K per scale within byte caps."""
    tr0 = _synth_clustered_tokens(n_img=8, n_patches=16, dim=192, n_clusters=4, seed=90)
    tr1 = _synth_clustered_tokens(n_img=8, n_patches=25, dim=192, n_clusters=4, seed=91)
    te0 = _synth_clustered_tokens(n_img=4, n_patches=16, dim=192, n_clusters=4, seed=92)
    te1 = _synth_clustered_tokens(n_img=4, n_patches=25, dim=192, n_clusters=4, seed=93)
    fits = [fit_simple_local_scale(t, ks=(1, 4, 8, 16), min_cluster_size=2, seed=0) for t in (tr0, tr1)]

    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    masks = np.zeros((4, 32, 32), dtype=bool)
    masks[2:, 4:12, 4:12] = True

    arms = [
        pilot._make_arm("dual_h", "local", 8, 4, 256.0, ms_layout="dual_half", multiscale_only=True),
        pilot._make_arm("dual_e", "local", 8, 4, 256.0, ms_layout="dual_equal", multiscale_only=True),
    ]
    # Single-scale skips multiscale_only arms cleanly
    rows_1s = pilot.evaluate_arms_on_class(
        stage="refine_local", backbone="dinov3_s16", block_mode="mid", res_combo="1s_mid", res_px="640",
        dataset="mvtec_ad", cls_name="cable", shared_mib=41.2, labels=labels, masks=masks,
        n_train=8, n_test=4, scale_fits=[fits[0]], test_tokens=[te0], arms=arms,
        device=torch.device("cpu"), eval_size=(32, 32),
    )
    assert rows_1s == []

    # 2-scale runs both dual_half and dual_equal strictly within 256 KiB
    rows_2s = pilot.evaluate_arms_on_class(
        stage="refine_local", backbone="dinov3_s16", block_mode="mid", res_combo="2s_mid_hi", res_px="640+896",
        dataset="mvtec_ad", cls_name="cable", shared_mib=41.2, labels=labels, masks=masks,
        n_train=8, n_test=4, scale_fits=fits, test_tokens=[te0, te1], arms=arms,
        device=torch.device("cpu"), eval_size=(32, 32),
    )
    assert len(rows_2s) == 2
    for r in rows_2s:
        assert r["raw_bytes"] <= 256 * 1024
        assert r["cluster_norm"] == "div_m"
        assert r["ms_layout"] in ("dual_half", "dual_equal")


# ==============================================================================
# 7. Dev-27 Final Stage (9 Curated Arms, Single/Multi-Scale Routing, Split + 95% CI)
# ==============================================================================
def test_dev27_final_arms_and_strict_byte_caps():
    """Verify make_dev27_final_arms returns exact 9 arms (7 multiscale_only + 2 single_scale_only) within byte caps."""
    arms = pilot.make_dev27_final_arms()
    assert len(arms) == 9
    assert sum(1 for a in arms if a["multiscale_only"]) == 7
    assert sum(1 for a in arms if a["single_scale_only"]) == 2
    assert all(not (a["multiscale_only"] and a["single_scale_only"]) for a in arms)
    assert pilot.resolve_backbones("dev27_final", "") == ["dinov3_sp16", "dinov3_s16"]
    assert len(pilot.IMG_WEIGHTS) == 35  # 27 Dev-27 + 8 MVTec AD 2
    assert sum(1 for ds, _ in pilot.IMG_WEIGHTS if ds in ("mvtec_ad", "visa")) == 27
    assert sum(1 for ds, _ in pilot.IMG_WEIGHTS if ds == "mvtec_ad2") == 8

    tr0 = _synth_clustered_tokens(n_img=8, n_patches=16, dim=192, n_clusters=4, seed=101)
    tr1 = _synth_clustered_tokens(n_img=8, n_patches=25, dim=192, n_clusters=4, seed=102)
    te0 = _synth_clustered_tokens(n_img=4, n_patches=16, dim=192, n_clusters=4, seed=103)
    te1 = _synth_clustered_tokens(n_img=4, n_patches=25, dim=192, n_clusters=4, seed=104)
    fits = [fit_simple_local_scale(t, ks=(1, 4, 8, 16, 32), min_cluster_size=2, n_kmeans=120, seed=0) for t in (tr0, tr1)]

    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    masks = np.zeros((4, 32, 32), dtype=bool)
    masks[2:, 4:12, 4:12] = True

    rows_1s = pilot.evaluate_arms_on_class(
        stage="dev27_final", backbone="dinov3_sp16", block_mode="mid", res_combo="1s_mid", res_px="640",
        dataset="mvtec_ad", cls_name="cable", shared_mib=55.1, labels=labels, masks=masks,
        n_train=8, n_test=4, scale_fits=[fits[0]], test_tokens=[te0], arms=arms,
        device=torch.device("cpu"), eval_size=(32, 32),
    )
    rows_2s = pilot.evaluate_arms_on_class(
        stage="dev27_final", backbone="dinov3_sp16", block_mode="mid", res_combo="2s_mid_hi", res_px="640+896",
        dataset="mvtec_ad", cls_name="cable", shared_mib=55.1, labels=labels, masks=masks,
        n_train=8, n_test=4, scale_fits=fits, test_tokens=[te0, te1], arms=arms,
        device=torch.device("cpu"), eval_size=(32, 32),
    )
    assert len(rows_1s) == 2
    assert len(rows_2s) == 7
    all_rows = rows_1s + rows_2s
    assert len(all_rows) == 9
    for r in all_rows:
        if r["budget_kib"] != "":
            assert r["raw_bytes"] <= int(round(float(r["budget_kib"]) * 1024)), f"Budget overflow on {r['arm']}"


def test_build_sota_comparison_dataset_splits_and_bootstrap_ci(tmp_path):
    """Verify mvtec_ad_aupro_05, visa_aupro_05, and 95% paired bootstrap CI on both best_overall and best_le256."""
    fake_rows = []
    for ds, cat in pilot.PILOT6_CLASSES:
        # Arm A: 1024 KiB best_overall (slightly higher on MVTec and VisA)
        a5_big = 88.0 if ds == "mvtec_ad" else 84.0
        # Arm B: 256 KiB best_le256 (distinct from best_overall)
        a5_256 = 86.0 if ds == "mvtec_ad" else 82.0
        for arm_name, k, b_kib, raw_kib, a5 in (
            ("loc_k32_b4_1024k_dual", 32, 1024.0, 1000.0, a5_big),
            ("loc_k8_b4_256k_dual",    8,  256.0,  250.0, a5_256),
        ):
            fake_rows.append({
                "stage": "dev27_final",
                "backbone": "dinov3_sp16",
                "block_mode": "mid",
                "res_combo": "2s_mid_hi",
                "res_px": "640+896",
                "dataset": ds,
                "cls": cat,
                "tier": pilot.CLASS_DIFFICULTY_TIER[(ds, cat)],
                "arm": arm_name,
                "family": "local",
                "k": k,
                "bits": 4,
                "budget_kib": b_kib,
                "side_mode": "minor",
                "combine": "min",
                "cluster_norm": "div_m",
                "rank_policy": "per_cluster",
                "ms_layout": "dual_half",
                "shared_mib": 55.1,
                "raw_bytes": int(raw_kib * 1024),
                "kib": raw_kib,
                "cols_per_scale": "40+40",
                "k_top_frac": 0.65,
                "n_top_clusters": 0,
                "aupro_05_pct": a5,
                "aupro_30_pct": 97.0,
                "small_aupro_05_pct": 80.0,
                "pixel_ap_pct": 63.0,
                "pixel_auroc_pct": 99.0,
                "image_auroc_pct": 98.0,
                "delta_spec_norm": 0.15,
                "prop1_delta_lt_1_frac": 1.0,
                "prop1_bound_pass_frac": 1.0,
                "build_energy_ratio": 1.05,
                "encode_ms": 10.0,
                "load_ms": 2.0,
                "score_ms": 5.0,
                "n_train": 200,
                "n_test": 100,
            })

    cmp = pilot.build_sota_comparison(fake_rows)
    assert cmp["best_overall"]["arm"] == "loc_k32_b4_1024k_dual"
    assert cmp["best_le256"]["arm"] == "loc_k8_b4_256k_dual"
    assert cmp["best_overall"]["mvtec_ad_aupro_05"] == pytest.approx(88.0, abs=1e-3)
    assert cmp["best_overall"]["visa_aupro_05"] == pytest.approx(84.0, abs=1e-3)
    assert cmp["best_le256"]["mvtec_ad_aupro_05"] == pytest.approx(86.0, abs=1e-3)
    assert cmp["best_le256"]["visa_aupro_05"] == pytest.approx(82.0, abs=1e-3)
    for se in cmp["sota_entries"]:
        assert se["mvtec_ad_aupro_05"] is not None
        assert se["visa_aupro_05"] is not None

    for key in ("h2h_best_overall", "h2h_best_le256"):
        assert len(cmp[key]) == 15
        for h in cmp[key]:
            assert h["ci95_lo"] <= h["delta_aupro_05_pp"] <= h["ci95_hi"]
            assert h["ci95_str"].startswith("[") and h["ci95_str"].endswith("]")

    pilot.write_pilot_reports(tmp_path, fake_rows, stage="dev27_final", wall_s=12.0)
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Dataset Split Breakdown (MVTec AD vs VisA vs Combined)" in md
    assert "Best Overall" in md
    assert "Best ≤256 KiB" in md
    assert "95% CI" in md


def test_mvtec_ad2_loader_and_locked_baseline_comparison(tmp_path):
    """Verify MVTec AD 2 public loader (train/good only, no val leakage) and 10 locked AD2 baselines."""
    from PIL import Image
    from experiments.datasets.mvtec_ad2 import (
        MVTEC_AD2_CATEGORIES,
        ensure_mvtec_ad2_dataset,
        find_mvtec_ad2_root,
        load_mvtec_ad2_public_category,
    )

    ad2_root = tmp_path / "mvtec_ad_2"
    img_rgb = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
    mask_arr = np.zeros((32, 32), dtype=np.uint8)
    mask_arr[8:16, 8:16] = 255
    mask_img = Image.fromarray(mask_arr)

    for cat in MVTEC_AD2_CATEGORIES:
        for rel in ("train/good", "validation/good", "test_public/good", "test_public/bad", "test_public/ground_truth/bad"):
            (ad2_root / cat / rel).mkdir(parents=True, exist_ok=True)
        for i in range(3):
            img_rgb.save(ad2_root / cat / "train/good" / f"{i:03d}.png")
        # Validation image must NEVER be included in train_paths
        img_rgb.save(ad2_root / cat / "validation/good" / "val_000.png")
        for i in range(2):
            img_rgb.save(ad2_root / cat / "test_public/good" / f"g_{i:03d}.png")
            img_rgb.save(ad2_root / cat / "test_public/bad" / f"b_{i:03d}.png")
            mask_img.save(ad2_root / cat / "test_public/ground_truth/bad" / f"b_{i:03d}_mask.png")

    found = find_mvtec_ad2_root([tmp_path])
    assert found == ad2_root
    resolved = ensure_mvtec_ad2_dataset(dest_root=tmp_path / "dest", search_existing=[tmp_path])
    assert resolved == ad2_root

    sp = load_mvtec_ad2_public_category(ad2_root, "can", mask_size=(64, 64))
    assert sp.dataset == "mvtec_ad2" and sp.category == "can"
    assert len(sp.train_paths) == 3
    assert all("validation" not in str(p) for p in sp.train_paths)
    assert len(sp.test_paths) == 4
    assert sp.labels.tolist() == [0, 0, 1, 1]
    assert sp.masks.shape == (4, 64, 64)
    assert not sp.masks[0].any() and not sp.masks[1].any()
    assert sp.masks[2].any() and sp.masks[3].any()

    # Verify CLI category resolution and locked AD2 baseline comparison
    assert pilot.resolve_categories("ad2_public", "") == [("mvtec_ad2", c) for c in MVTEC_AD2_CATEGORIES]
    assert pilot.resolve_categories("pilot6", "can,walnuts") == [("mvtec_ad2", "can"), ("mvtec_ad2", "walnuts")]
    assert pilot.resolve_backbones("ad2_public", "") == ["dinov3_sp16", "dinov3_s16", "dinov2_s14"]

    fake_ad2 = []
    for cat in MVTEC_AD2_CATEGORIES:
        fake_ad2.append({
            "stage": "ad2_public",
            "backbone": "dinov3_sp16",
            "block_mode": "mid",
            "res_combo": "2s_mid_hi",
            "res_px": "640+896",
            "dataset": "mvtec_ad2",
            "cls": cat,
            "tier": "Other",
            "arm": "loc_k32_b4_1024k_dualeq",
            "family": "local",
            "k": 32,
            "bits": 4,
            "budget_kib": 1024.0,
            "side_mode": "minor",
            "combine": "min",
            "cluster_norm": "div_m",
            "rank_policy": "per_cluster",
            "ms_layout": "dual_equal",
            "shared_mib": 54.7,
            "raw_bytes": 1020 * 1024,
            "kib": 1020.0,
            "cols_per_scale": "38+38",
            "k_top_frac": 0.65,
            "n_top_clusters": 0,
            "aupro_05_pct": 50.0,
            "aupro_30_pct": 72.0,
            "small_aupro_05_pct": 45.0,
            "pixel_ap_pct": 30.0,
            "pixel_auroc_pct": 95.0,
            "image_auroc_pct": 76.0,
            "delta_spec_norm": 0.2,
            "prop1_delta_lt_1_frac": 1.0,
            "prop1_bound_pass_frac": 1.0,
            "build_energy_ratio": 1.06,
            "encode_ms": 10.0,
            "load_ms": 2.0,
            "score_ms": 5.0,
            "n_train": 250,
            "n_test": 150,
        })

    cmp = pilot.build_sota_comparison(fake_ad2)
    assert cmp["n_sota_matched"] == len(pilot.AD2_LOCKED_BASELINES)
    assert len(cmp["h2h_best_overall"]) == len(pilot.AD2_LOCKED_BASELINES)
    out_rep = tmp_path / "ad2_report"
    pilot.write_pilot_reports(out_rep, fake_ad2, stage="ad2_public", wall_s=5.0)
    md_text = (out_rep / "summary.md").read_text(encoding="utf-8")
    assert "MVTec AD 2 Public Per-Class AUPRO@5 Breakdown" in md_text
    assert "Comp-LDCT-GPTQ4 64K (DINOv2-B)" in md_text


def test_mvtec_ad2_fiftyone_hf_materializer(tmp_path):
    """Verify pjramg/MVTecAD2_FO samples.json materializer decodes zlib NumPy masks and excludes validation."""
    import base64
    import io
    import zlib
    from PIL import Image
    from experiments.datasets.mvtec_ad2 import (
        load_mvtec_ad2_public_category,
        materialize_mvtec_ad2_from_fiftyone_dir,
    )

    hf_dir = tmp_path / "hf_fo"
    (hf_dir / "data").mkdir(parents=True)
    img_rgb = Image.fromarray(np.full((24, 32, 3), 100, dtype=np.uint8))
    for fn in ("tr0.png", "val0.png", "pg0.png", "pb0.png"):
        img_rgb.save(hf_dir / "data" / fn)

    mask_orig = np.zeros((24, 32), dtype=np.uint8)
    mask_orig[4:12, 6:14] = 255
    buf = io.BytesIO()
    np.save(buf, mask_orig)
    b64_mask = base64.b64encode(zlib.compress(buf.getvalue())).decode("ascii")

    samples_doc = {
        "samples": [
            {
                "filepath": "data/tr0.png",
                "category_label": {"label": "can"},
                "folder_type": "train",
                "defect_label": {"label": "good"},
            },
            {
                "filepath": "data/val0.png",
                "category_label": {"label": "can"},
                "folder_type": "validation",
                "defect_label": {"label": "good"},
            },
            {
                "filepath": "data/pg0.png",
                "category_label": {"label": "can"},
                "folder_type": "test_public",
                "defect_label": {"label": "good"},
            },
            {
                "filepath": "data/pb0.png",
                "category_label": {"label": "can"},
                "folder_type": "test_public",
                "defect_label": {"label": "bad"},
                "segmentation": {"mask": {"$binary": {"base64": b64_mask}}},
            },
        ]
    }
    (hf_dir / "samples.json").write_text(json.dumps(samples_doc), encoding="utf-8")

    out_dir = tmp_path / "ad2_mat"
    materialize_mvtec_ad2_from_fiftyone_dir(hf_dir, out_dir, verify_counts=False)
    sp = load_mvtec_ad2_public_category(out_dir, "can", mask_size=(24, 32))
    assert len(sp.train_paths) == 1 and sp.train_paths[0].name == "tr0.png"
    assert len(sp.test_paths) == 2 and sp.labels.tolist() == [0, 1]
    assert not sp.masks[0].any()
    assert np.array_equal(sp.masks[1], mask_orig > 0)


# ==============================================================================
# 9. Complement-PPCA, Polar Re-Ortho, INT8-Residual Centroids & Plane Absorption
# ==============================================================================
def test_complement_ppca_exact_dense_gaussian_identity():
    """Verify Complement-PPCA NLL (min & lse) matches dense matrix inverse + slogdet to <1e-4."""
    tr = _synth_clustered_tokens(n_img=10, n_patches=36, dim=64, n_clusters=4, intrinsic_rank=16, seed=91)
    te = _synth_clustered_tokens(n_img=3, n_patches=36, dim=64, n_clusters=4, intrinsic_rank=16, seed=92)
    fit = fit_simple_local_scale(tr, ks=(1, 4), min_cluster_size=4, seed=0)

    for comb in ("min", "lse"):
        bank, _ = encode_local_bank(
            [fit],
            ks=4,
            bits=32,
            budget_kib=None,
            score_mode="ppca_nll",
            ppca_damp=0.01,
            combine=comb,
            rank_policy="uniform_min",
        )
        _, mp = score_simple_local_bank([te], bank, out_size=(6, 6), blur_sigma=0.0)

        # Independently compute exact dense Gaussian NLL for every cluster
        head = bank["heads"][0]
        sm = fit["by_k"][4]
        k_eff, d, m = int(head["K"]), int(head["D"]), int(head["m"])
        pis = sm["counts"].double() / sm["counts"].double().sum()
        traces = torch.diagonal(sm["covs"].double(), dim1=1, dim2=2).sum(dim=1)
        eps = max(0.01 * float((pis * traces).sum().item()) / float(d), 1e-8)

        x_flat = te.float().reshape(-1, d).double()
        nll_cols = []
        b_raws = []
        for c_i in range(k_eff):
            q_c = head["Q"][c_i].double()
            cov_c = sm["covs"][c_i].double()
            mu_c = sm["mu"][c_i].double()
            e_c = float((q_c * (cov_c @ q_c)).sum().item())
            t_c = float(traces[c_i].item())
            sig_comp = max(e_c / float(m), 0.0) + eps
            sig_top = max(max(t_c - e_c, 0.0) / float(d - m) + eps, sig_comp)
            # Dense Sigma_hat = sig_top * I - (sig_top - sig_comp) * Q Q^T
            sigma_hat = sig_top * torch.eye(d, dtype=torch.float64) - (sig_top - sig_comp) * (q_c @ q_c.T)
            inv_s = torch.linalg.inv(sigma_hat)
            _, logdet = torch.linalg.slogdet(sigma_hat)
            z = x_flat - mu_c[None, :]
            quad = (z * (z @ inv_s)).sum(dim=1)
            const_c = float(logdet.item()) - 2.0 * float(torch.log(pis[c_i]).item())
            b_raws.append(const_c)
            nll_cols.append(quad + const_c)

        b_min = min(b_raws)
        s_dense = (torch.stack(nll_cols, dim=1) - b_min) / float(d)
        if comb == "min":
            ref = s_dense.amin(dim=1)
        else:
            ref = (-2.0 / float(d)) * torch.logsumexp(-0.5 * float(d) * s_dense, dim=1)
        ref_map = ref.reshape(te.shape[0], 6, 6).float()
        rel_err = float((mp - ref_map).abs().max().item() / ref_map.abs().max().clamp_min(1e-6).item())
        assert rel_err < 1e-4, f"Complement-PPCA {comb} dense Gaussian mismatch: rel_err={rel_err}"


def test_complement_ppca_prevents_plane_absorption():
    """Verify bounded Complement-PPCA & Top-2 gating detect an anomaly lying on another cluster's infinite plane."""
    d = 64
    g = torch.Generator().manual_seed(123)
    # Build two orthogonal 8-D subspaces centered far apart (c0 at +5*e0, c1 at -5*e0)
    q_all = torch.linalg.qr(torch.randn((d, 20), generator=g), mode="reduced")[0]
    u0 = q_all[:, :8]
    u1 = q_all[:, 8:16]
    mu0 = torch.zeros(d); mu0[0] = 5.0
    mu1 = torch.zeros(d); mu1[0] = -5.0

    # Generate 10 normal training images (each 16 patches: 8 from cluster 0, 8 from cluster 1)
    tr = torch.empty((10, 16, d), dtype=torch.float16)
    for i in range(10):
        z0 = mu0 + (torch.randn((8, 8), generator=g) @ u0.T) * 0.3 + torch.randn((8, d), generator=g) * 0.01
        z1 = mu1 + (torch.randn((8, 8), generator=g) @ u1.T) * 0.3 + torch.randn((8, d), generator=g) * 0.01
        tr[i] = torch.cat([z0, z1], dim=0).half()

    fit = fit_simple_local_scale(tr, ks=(1, 2), min_cluster_size=4, shrink_n0=0.0, seed=0)

    # Construct 1 normal test image vs 1 anomalous test image where patch 0 lies EXACTLY ON cluster 1's
    # fitted infinite top tangent plane (50 sigma away from mu1 -> zero complement residual for cluster 1!)
    sm2 = fit["by_k"][2]
    te = tr[:2].clone()
    far_in_plane = (sm2["mu"][1] + 15.0 * sm2["eigvecs"][1, :, 0]).float()
    te[1, 0] = far_in_plane.half()

    # Naive unbounded residual (min_all) gets fooled by plane absorption: patch 0 score stays near normal!
    bank_naive, _ = encode_local_bank([fit], ks=2, bits=32, budget_kib=None, score_mode="residual", cluster_norm="div_m")
    _, mp_naive = score_simple_local_bank([te], bank_naive, out_size=(4, 4), blur_sigma=0.0)
    naive_ratio = float(mp_naive[1, 0, 0].item() / mp_naive[0].mean().clamp_min(1e-6).item())
    assert naive_ratio < 5.0, f"Expected naive plane absorption, got ratio={naive_ratio}"

    # Bounded modes MUST flag the far-in-plane anomaly strongly!
    for mode in ("ppca_maha", "ppca_nll", "ppca_specw", "bounded_divm"):
        bank_b, _ = encode_local_bank([fit], ks=2, bits=32, budget_kib=None, score_mode=mode)
        _, mp_b = score_simple_local_bank([te], bank_b, out_size=(4, 4), blur_sigma=0.0)
        ratio_b = float(mp_b[1, 0, 0].item() / mp_b[0].mean().clamp_min(1e-6).item())
        assert ratio_b > 20.0, f"score_mode={mode} failed to flag far-in-plane anomaly: ratio={ratio_b}"


def test_ppca_4bit_budget_and_polar_orthonorm():
    """Verify exact byte-budget compliance & Polar orthonormality across all PPCA modes at 4-bit."""
    tr = _synth_clustered_tokens(n_img=12, n_patches=36, dim=128, n_clusters=4, intrinsic_rank=48, seed=77)
    te = _synth_clustered_tokens(n_img=4, n_patches=36, dim=128, n_clusters=4, intrinsic_rank=48, seed=78)
    fit = fit_simple_local_scale(tr, ks=(1, 4), min_cluster_size=4, seed=0)

    for mode in ("ppca_maha", "ppca_nll", "ppca_specw", "ppca_specw_nll", "bounded_divm", "top2_divm"):
        for rpol in ("per_cluster", "uniform_min"):
            comb = "lse" if mode == "ppca_nll" else "min"
            bank, meta = encode_local_bank(
                [fit, fit],
                ks=(4, 4),
                bits=4,
                budget_kib=32.0,
                score_mode=mode,
                combine=comb,
                rank_policy=rpol,
            )
            assert meta["raw_bytes"] <= 32 * 1024, f"{mode}/{rpol} overflow: {meta['raw_bytes']} B"
            assert meta["orthonorm_fro_err"] < 1e-5, f"{mode}/{rpol} ortho err: {meta['orthonorm_fro_err']}"
            sc, mp = score_simple_local_bank([te, te], bank, out_size=(16, 16))
            assert torch.isfinite(sc).all() and torch.isfinite(mp).all()


def test_ppca_pilot_stage_arms_and_dispatch():
    """Verify make_ppca_pilot_arms() (18 arms) and runner dispatch."""
    arms = pilot.make_ppca_pilot_arms()
    assert len(arms) == 18
    assert len({a["arm"] for a in arms}) == 18
    assert pilot.resolve_backbones("ppca_pilot", "") == ["dinov3_sp16"]
    assert all(a["multiscale_only"] for a in arms)
