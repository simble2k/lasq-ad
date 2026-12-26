"""Mathematical properties of the codec (ported from the original test-suite)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lasq_ad.bank import encode_bank, load_bank
from lasq_ad.pca import compute_build_cov_f64, fit_pca_spectrum, select_basis
from lasq_ad.quantizers import (
    _choose_s1_clipped_scales,
    quantize_int4_columns,
    quantize_pack_int4_columns,
    unpack_dequant_int4_columns,
)
from lasq_ad.rotation import dct2_matrix, dct_2d, left_dct, peak_to_l2
from lasq_ad.scoring import score_single_scale_tokens
from lasq_ad.synthetic import make_tokens

CPU = torch.device("cpu")


def _basis(dim=48, m=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, m, generator=g, dtype=torch.float64))
    return q.float()


@pytest.mark.parametrize("n", [1, 2, 7, 64, 768])
def test_dct_is_orthonormal(n):
    c = dct2_matrix(n, dtype=torch.float64)
    assert torch.allclose(c @ c.T, torch.eye(n, dtype=torch.float64), atol=1e-12)


def test_right_rotation_does_not_change_the_span():
    u = _basis()
    v = dct_2d(u)
    left_only = dct2_matrix(u.shape[0]).T @ v  # what the decoder does (undo the left factor only)
    p1 = u @ u.T
    q, _ = torch.linalg.qr(left_only)
    assert torch.allclose(q @ q.T, p1, atol=1e-5)


def test_left_dct_spreads_outliers():
    u = torch.zeros(64, 4)
    u[3, 0] = u[10, 1] = u[20, 2] = u[40, 3] = 1.0  # one-hot columns: peak/L2 = 1
    assert peak_to_l2(u).min() == 1.0
    assert peak_to_l2(left_dct(u)).max() < 0.25


@pytest.mark.parametrize("dim", [47, 48])
def test_int4_pack_roundtrip(dim):
    u = _basis(dim=dim)
    packed, scales = quantize_pack_int4_columns(u)
    assert packed.shape == ((dim + 1) // 2, u.shape[1])
    rec = unpack_dequant_int4_columns(packed, scales, dim, CPU)
    step = torch.as_tensor(scales, dtype=torch.float32)
    assert torch.all((rec - u).abs() <= 0.5 * step[None, :] + 1e-6)


def test_gptq_with_identity_hessian_equals_rtn():
    """No correlation to exploit -> GPTQ error feedback is zero -> same codes as RTN."""
    u = _basis(dim=40, m=10, seed=3)
    cov = torch.eye(40, dtype=torch.float64)
    p_rtn, s_rtn, _ = quantize_int4_columns(u, cov, solver="rtn")
    p_eye, s_eye, _ = quantize_int4_columns(u, cov, solver="gptq", hessian_mode="identity")
    assert np.array_equal(p_rtn, p_eye) and np.array_equal(s_rtn, s_eye)


def test_gptq_reduces_covariance_weighted_error():
    build = make_tokens(64, n_images=60, grids=(8,), seed=5)[0]
    sp = fit_pca_spectrum(build)
    cov = compute_build_cov_f64(build)[1]
    _, u, _ = select_basis(sp, "minor", max_cols=10)

    def weighted_err(solver):
        packed, scales, _ = quantize_int4_columns(u, cov, solver=solver)
        v_hat = unpack_dequant_int4_columns(packed, scales, 64, CPU).double()
        du = dct2_matrix(64, dtype=torch.float64).T @ v_hat - u.double()
        return float(torch.trace(du.T @ cov @ du))

    assert weighted_err("gptq") < weighted_err("rtn")


def test_mse_clip_ties_keep_the_larger_alpha():
    v = torch.tensor([[1.0], [0.0], [0.0]])  # a lone spike: alpha = 1 is exact, ties resolve to 1
    _, diag = _choose_s1_clipped_scales(v)
    assert diag["mean_alpha"] == 1.0


def test_complement_and_pca_scores_agree_at_full_rank():
    build, test = make_tokens(32, n_images=60, grids=(4,), seed=7), make_tokens(32, n_images=3, grids=(4,), seed=8)
    sp = fit_pca_spectrum(build[0])
    comp = load_bank(encode_bank([sp], "Comp-FP16")["payload"])
    pca = load_bank(encode_bank([sp], "PCA-FP16")["payload"])
    a = score_single_scale_tokens(test[0], comp["heads"][0], CPU)
    b = score_single_scale_tokens(test[0], pca["heads"][0], CPU)
    assert torch.allclose(a, b, rtol=2e-2, atol=1e-2)


def test_qr_makes_decoded_basis_orthonormal():
    build = make_tokens(64, n_images=60, grids=(4, 8), seed=9)
    spectra = [fit_pca_spectrum(t) for t in build]
    loaded = load_bank(encode_bank(spectra, "Comp-RTN4")["payload"])
    for d in loaded["diagnostics"]:
        assert d["orthonorm_fro_err"] < 1e-4 and not d["rank_deficient"]


@pytest.mark.parametrize("kib", [1.5, 3.0])
def test_budget_is_a_hard_cap(kib):
    build = make_tokens(64, n_images=60, grids=(4, 8), seed=11)
    spectra = [fit_pca_spectrum(t) for t in build]
    covs = [compute_build_cov_f64(t)[1] for t in build]
    for method in ("Comp-INT8", "Comp-LDCT-GPTQ4", "PCA-INT8"):
        enc = encode_bank(spectra, method, budget_kib=kib, covs=covs)
        assert enc["raw_bytes"] <= kib * 1024 and enc["feasible"]


def test_comp_methods_refuse_a_pca_side_selection():
    # a spectrum where the PCA side is smaller: the adaptive rule picks "top"
    build = make_tokens(32, n_images=60, grids=(4,), seed=12, decay=1.0)
    sp = fit_pca_spectrum(build[0])
    cov = compute_build_cov_f64(build[0])[1]
    assert sp.adaptive_side == "top"
    with pytest.raises(ValueError, match="Adapt-INT8"):
        encode_bank([sp], "Comp-INT8")
    assert encode_bank([sp], "Adapt-INT8")["sides_per_scale"] == ["top"]
    # explicit side_mode="minor" allows cross-backbone / low-tau complement ablations
    forced = encode_bank([sp], "Comp-LDCT-GPTQ4", covs=[cov], side_mode="minor")
    assert forced["sides_per_scale"] == ["minor"]
    with pytest.raises(ValueError):
        encode_bank([sp], "Comp-INT8", side_mode="top")


def test_encode_bank_ablation_knobs():
    build = make_tokens(64, n_images=60, grids=(4, 8), seed=13)
    spectra = [fit_pca_spectrum(t) for t in build]
    covs = [compute_build_cov_f64(t)[1] for t in build]
    enc = encode_bank(
        spectra, "Comp-LDCT-GPTQ4", budget_kib=2.5, covs=covs,
        gamma=0.1, order_mode="asc", hessian_mode="interp", offdiag_lambda=0.5,
        minor_strategy="strided", allocation_mode="rank_proportional", scale_weights=(0.5, 0.5),
    )
    assert enc["feasible"] and enc["header"]["minor_strategy"] == "strided"
    assert enc["header"]["alloc"] == "rank_proportional" and enc["header"]["sw"] == [0.5, 0.5]
    with pytest.raises(ValueError):
        encode_bank(spectra, "Comp-INT8", gamma=0.1)


def test_scoring_micro_controls():
    from lasq_ad.scoring import score_images

    build = make_tokens(64, n_images=60, grids=(4, 8), seed=14)
    test = make_tokens(64, n_images=4, grids=(4, 8), seed=15, anomaly_strength=3.0)
    spectra = [fit_pca_spectrum(t) for t in build]
    covs = [compute_build_cov_f64(t)[1] for t in build]
    loaded = load_bank(encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=3.0, covs=covs)["payload"])

    s_def, m_def = score_images(test, loaded)
    s_k3, m_k3 = score_images(test, loaded, blur_mode="gaussian_k3_s4")
    assert torch.equal(s_def, s_k3) and torch.equal(m_def, m_k3)

    s_none, m_none = score_images(test, loaded, blur_mode="none")
    s_box, m_box = score_images(test, loaded, blur_mode="box3")
    s_k25, m_k25 = score_images(test, loaded, blur_mode="gaussian_k25_s4")
    assert m_none.shape == m_box.shape == m_k25.shape == m_def.shape
    assert not torch.equal(m_none, m_box) and not torch.equal(m_box, m_k25)

    s_w50, _ = score_images(test, loaded, scale_weights=(0.5, 0.5))
    s_top05, _ = score_images(test, loaded, mtop_frac=0.005)
    s_top20, _ = score_images(test, loaded, mtop_frac=0.02)
    assert torch.all(s_top05 >= s_def - 1e-6) and torch.all(s_def >= s_top20 - 1e-6)
    assert not torch.equal(s_w50, s_def)


def test_make_spectrum_for_tau_matches_refit():
    from lasq_ad.pca import make_spectrum_for_tau

    tokens = make_tokens(64, n_images=50, grids=(4,), seed=16)[0]
    base = fit_pca_spectrum(tokens, ev_threshold=0.99)
    for tau in (0.90, 0.95, 0.98, 0.99, 0.995):
        ref = fit_pca_spectrum(tokens, ev_threshold=tau)
        fast = make_spectrum_for_tau(base, tau)
        assert fast.k_top == ref.k_top
        assert fast.adaptive_side == ref.adaptive_side
        assert fast.ev_threshold == tau


def test_feature_ablation_plumbing_on_cpu(monkeypatch):
    from pathlib import Path
    from lasq_ad import features

    # 1) WRN50 PatchCore-style aggregation shape
    f2 = torch.randn(2, 512, 28, 28)
    f3 = torch.randn(2, 1024, 14, 14)
    agg = features.aggregate_wrn50_layer2_layer3(f2, f3)
    assert agg.shape == (2, 784, 1536)

    # 2) Locked 392+784 DINOv2 extraction + CLIP extractor (no weights/torchvision needed)
    seen_calls: list[tuple[tuple[int, ...], list[int], bool]] = []

    class _StubViT:
        def forward_intermediates(self, x, *, indices, norm, stop_early, output_fmt, intermediates_only, return_prefix_tokens=False):
            assert stop_early and output_fmt == "NLC" and intermediates_only
            seen_calls.append((tuple(x.shape), list(indices), norm))
            b, _, h, _ = x.shape
            n_patch = (h // 14) ** 2
            toks = [torch.full((b, n_patch, 8), float(idx), dtype=torch.float16) for idx in indices]
            return [(t, torch.zeros((b, 1, 8), dtype=torch.float16)) for t in toks] if return_prefix_tokens else toks

    def _fake_iter(paths, preprocessing, batch_size, *, sizes=features.SIZES, **kw):
        yield tuple(torch.zeros((len(paths), 3, s, s)) for s in sizes)

    monkeypatch.setattr(features, "_iter_batches", _fake_iter)
    toks = features.extract_tokens([Path("a.png"), Path("b.png")], _StubViT(), device="cpu")
    assert [tuple(t.shape) for t in toks] == [(2, 784, 8), (2, 3136, 8)]
    assert torch.allclose(toks[0].float(), torch.full_like(toks[0].float(), 6.5))
    assert seen_calls[0][1] == [5, 6, 7, 8] and seen_calls[0][2] is False

    clip_toks = features.extract_clip_vit_tokens([Path("a.png")], _StubViT(), device="cpu")
    assert clip_toks.shape == (1, (224 // 14) ** 2, 8)
    assert seen_calls[-1][1] == [5, 6, 7, 8] and seen_calls[-1][2] is True


def test_single_scale_encode_and_score_defaults():
    from lasq_ad.scoring import score_images

    build = make_tokens(64, n_images=50, grids=(4,), seed=17)
    test = make_tokens(64, n_images=4, grids=(4,), seed=18, anomaly_strength=3.0)
    spectra = [fit_pca_spectrum(build[0])]
    covs = [compute_build_cov_f64(build[0])[1]]

    for method, extra in (
        ("PCA-FP16", {}),
        ("PCA-LDCT-GPTQ4", {"budget_kib": 2.0, "covs": covs}),
        ("Adapt-LDCT-GPTQ4", {"budget_kib": 2.0, "covs": covs}),
        ("Comp-LDCT-GPTQ4", {"budget_kib": 2.0, "covs": covs, "side_mode": "minor"}),
    ):
        enc = encode_bank(spectra, method, **extra)
        assert enc["header"]["sw"] == [1.0]
        scores, maps = score_images(test, load_bank(enc["payload"]), out_size=(256, 256))
        assert scores.shape == (4,) and maps.shape == (4, 256, 256)
        assert torch.isfinite(scores).all() and torch.isfinite(maps).all()

    with pytest.raises(ValueError):
        encode_bank(spectra, "PCA-FP16", scale_weights=(0.4, 0.6))
