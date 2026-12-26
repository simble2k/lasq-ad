"""100%-train full-frame ablation & baseline runner for SC203 (MVTec AD + VisA, 256x256).

Designed to eliminate all hyperparameter/architecture guesswork on the 100% official
train split (3,629 MVTec AD + 8,659 VisA normal train images, full-frame, 256x256):

Groups (87 arms per class):
  - rate_quality (22) : Full-rank anchors + 16..256 KiB + full rate-quality curves (Comp/PCA x GPTQ4/INT8)
  - components   (12) : Rotation x quantizer component ablation (Raw4, DCT2D-RTN4, LDCT-RTN4, Clip4, GPTQ4)
  - hessian       (4) : GPTQ Hessian mechanism ablation (H=identity, H=diag, H=interp 0.5, diag(H)-Clip4)
  - postproc     (13) : Full scale-fusion sweep (0.2/0.8..0.7/0.3), blur (none/box3/k25), mtop (0.5%/2%), 1-scale
  - allocation    (6) : Strided tail selection, rank-proportional split, and 40/60 fusion-ratio byte split (@64/128 KiB)
  - oracle        (4) : Unquantized FP32 ceiling keeping the exact same complement columns (@16..128 KiB)
  - baselines     (6) : RP-PCA-Tight-FP16 (@64/128/256 KiB), Mahalanobis-LW, DiagGauss-LW, MeanOnly
  - resolutions  (11) : Multi-resolution sweep (224, 392, 518, 784 single-scale + 224+392, 224+518, 392+518, 518+784)
  - blocks        (9) : Single-pass DINOv2-B/14 block-depth sweep (early 1..4, mid 5..8, mid+ 5..9, late 8..11)

Memory & speed optimizations:
  - Single-pass float64 Chan online PCA/covariance (< 50 MB RAM across all resolutions & block groups)
  - All 4 DINOv2 block groups (1..4, 5..8, 5..9, 8..11) extracted in ONE 12-block forward pass
  - Atomic per-class JSON checkpoints + atomic CSV/stats/bootstrap rebuild after every class
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gc
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any
import zlib

import numpy as np
import torch


def _ensure_repo_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


_ensure_repo_on_path()

from lasq_ad.bank import deserialize_class_bank, encode_bank, load_bank  # noqa: E402
from lasq_ad.features import BLOCKS, SIZES, _iter_batches, load_dinov2_encoder  # noqa: E402
from lasq_ad.metrics import (  # noqa: E402
    ExtendedLocalization,
    _fast_aupro_curve_per_image,
    _integrate_pro_batch,
    evaluate_predictions,
)
from lasq_ad.pca import PCASpectrum, select_basis  # noqa: E402
from lasq_ad.quantizers import dequantize_int8_columns, unpack_dequant_int4_columns  # noqa: E402
from lasq_ad.rotation import dct2_matrix  # noqa: E402
from lasq_ad.scoring import score_multiscale_bank  # noqa: E402
from lasq_ad.stats import holm_bonferroni_adjust, stratified_class_level_inference  # noqa: E402

from experiments.baselines import (  # noqa: E402
    encode_and_load_rp_pca_tight,
    encode_int4_weighted_byte_split,
    score_gaussian_baseline,
    score_rp_pca_bank,
)
from experiments.datasets.mvtec_visa import (  # noqa: E402
    EXPECTED_OFFICIAL_TRAIN_TOTALS,
    MVTEC_CATEGORIES,
    VISA_CATEGORIES,
    ClassSplit,
    count_train_images,
    find_mvtec_root,
    find_visa_root,
    load_mvtec_category,
    load_visa_category,
)
from experiments.streaming_pca import OnlineCovAccumulator  # noqa: E402

ALL_GROUPS: tuple[str, ...] = (
    "rate_quality", "components", "hessian", "postproc", "allocation",
    "oracle", "baselines", "resolutions", "blocks",
)

DINO_BLOCK_GROUPS: dict[str, tuple[int, ...]] = {
    "early_1_4": (1, 2, 3, 4),
    "mid_5_8": (5, 6, 7, 8),
    "midplus_5_9": (5, 6, 7, 8, 9),
    "late_8_11": (8, 9, 10, 11),
}

EXTRA_RESOLUTIONS: tuple[int, ...] = (224, 518)

PRIMARY_CSV_COLS: list[str] = [
    "backbone", "dataset", "cls", "arm", "kib",
    "aupro_05_pct", "aupro_30_pct", "pixel_ap_pct", "image_auroc_pct",
]

DETAILED_CSV_COLS: list[str] = PRIMARY_CSV_COLS + [
    "small_aupro_05_pct", "zip_kib", "load_ms", "cols_392", "cols_784", "sides",
    "sin_theta_max", "orthonorm_fro_err", "build_energy_ratio", "m3_bound_holds",
    "n_train", "n_test", "payload_sha256",
]

# Headline contrasts evaluated by BOTH class-level BCa/sign-flip stats and paired image-cluster bootstrap
HEADLINE_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("s2_64k_vs_rp_pca_tight_64k", "s2_adaptive_64k", "rp_pca_tight_64k"),
    ("s2_64k_vs_ldct_rtn4_64k", "s2_adaptive_64k", "ldct_rtn4_64k"),
    ("s2_64k_vs_raw_rtn4_64k", "s2_adaptive_64k", "raw_rtn4_64k"),
    ("s2_64k_vs_int8_64k", "s2_adaptive_64k", "int8_adaptive_64k"),
    ("s2_64k_vs_pca_s2_64k", "s2_adaptive_64k", "s2_top_64k"),
    ("s2_64k_vs_fp32_oracle_64k", "s2_adaptive_64k", "fp32_oracle_64k"),
    ("s2_64k_vs_fusion_50_50", "s2_adaptive_64k", "s2_64k_fusion_50_50"),
    ("s2_64k_vs_single_784", "s2_adaptive_64k", "s2_64k_single_784"),
    ("s2_64k_vs_res_392_518", "s2_adaptive_64k", "res_392_518_s2_64k"),
    ("s2_64k_vs_res_518_784", "s2_adaptive_64k", "res_518_784_s2_64k"),
    ("s2_64k_vs_blk_early_1_4", "s2_adaptive_64k", "blk_early_1_4_s2_64k"),
    ("s2_64k_vs_blk_midplus_5_9", "s2_adaptive_64k", "blk_midplus_5_9_s2_64k"),
    ("s2_64k_vs_blk_late_8_11", "s2_adaptive_64k", "blk_late_8_11_s2_64k"),
    ("s2_full_vs_fp16_full", "s2_adaptive_full", "fp16_top_full"),
    ("int8_full_vs_fp16_full", "int8_adaptive_full", "fp16_top_full"),
    ("s2_16k_vs_ldct_rtn4_16k", "s2_adaptive_16k", "ldct_rtn4_16k"),
    ("s2_16k_vs_int8_16k", "s2_adaptive_16k", "int8_adaptive_16k"),
)

BOOTSTRAP_ARMS: frozenset[str] = frozenset(
    arm for _, a, b in HEADLINE_CONTRASTS for arm in (a, b)
)


@torch.no_grad()
def extract_single_pass_train_and_test(
    train_paths: list[Path],
    test_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    need_blocks: bool,
    need_resolutions: bool,
    batch_size: int = 8,
    workers: int = 4,
    ev_threshold: float = 0.99,
) -> dict[str, Any]:
    """Extract all required train spectra/covs (streaming float64) and test tokens in minimal passes.

    - Main pass (392 + 784): runs blocks 0..11 once if ``need_blocks`` else 0..8, populating
      ``mid_5_8`` (exact locked protocol) plus ``early_1_4``, ``midplus_5_9``, ``late_8_11``.
    - Optional extra-resolution pass (224 + 518, blocks 5..8 only): runs when ``need_resolutions`` is True.
    """
    active_bgs = list(DINO_BLOCK_GROUPS.keys()) if need_blocks else ["mid_5_8"]
    all_indices = sorted({idx for bg in active_bgs for idx in DINO_BLOCK_GROUPS[bg]})
    idx_pos = {idx: pos for pos, idx in enumerate(all_indices)}

    def _pool_groups(levels: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for bg in active_bgs:
            b_idxs = DINO_BLOCK_GROUPS[bg]
            mean_t = sum(levels[idx_pos[i]].float() for i in b_idxs) / float(len(b_idxs))
            out[bg] = mean_t.half()
        return out

    # 1) Streaming train pass for 392 + 784 (all active block groups simultaneously)
    accs_main: dict[str, list[OnlineCovAccumulator | None]] = {bg: [None, None] for bg in active_bgs}
    for b392, b784 in _iter_batches(train_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        lv392_raw = encoder.forward_intermediates(
            b392.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=all_indices, norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        lv392 = [t[0] for t in lv392_raw]
        lv784 = encoder.forward_intermediates(
            b784.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=all_indices, norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True,
        )
        for s_idx, lv in enumerate((lv392, lv784)):
            pooled = _pool_groups(lv)
            for bg, tok in pooled.items():
                if accs_main[bg][s_idx] is None:
                    accs_main[bg][s_idx] = OnlineCovAccumulator(int(tok.shape[-1]), device=device)
                accs_main[bg][s_idx].update(tok)

    main_stats: dict[str, tuple[list[PCASpectrum], list[torch.Tensor], list[torch.Tensor]]] = {}
    for bg in active_bgs:
        sps, mus, covs = [], [], []
        for acc in accs_main[bg]:
            assert acc is not None, "No training batches processed"
            sp, cov = acc.finalize(ev_threshold=ev_threshold)
            sps.append(sp)
            mus.append(acc.mu.cpu().contiguous())
            covs.append(cov)
        main_stats[bg] = (sps, mus, covs)

    # 2) Test pass for 392 + 784 (all active block groups simultaneously)
    test_chunks: dict[str, list[list[torch.Tensor]]] = {bg: [[], []] for bg in active_bgs}
    for b392, b784 in _iter_batches(test_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        lv392_raw = encoder.forward_intermediates(
            b392.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=all_indices, norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        lv392 = [t[0] for t in lv392_raw]
        lv784 = encoder.forward_intermediates(
            b784.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=all_indices, norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True,
        )
        for s_idx, lv in enumerate((lv392, lv784)):
            pooled = _pool_groups(lv)
            for bg, tok in pooled.items():
                test_chunks[bg][s_idx].append(tok.cpu())

    test_main: dict[str, list[torch.Tensor]] = {
        bg: [torch.cat(test_chunks[bg][0], dim=0), torch.cat(test_chunks[bg][1], dim=0)]
        for bg in active_bgs
    }

    # 3) Optional extra-resolution pass (224 + 518, blocks 5..8 only)
    extra_res_stats: dict[int, tuple[PCASpectrum, torch.Tensor, torch.Tensor]] = {}
    extra_res_test: dict[int, torch.Tensor] = {}
    if need_resolutions:
        accs_ex: dict[int, OnlineCovAccumulator | None] = {s: None for s in EXTRA_RESOLUTIONS}
        for batches in _iter_batches(train_paths, "full-frame", batch_size, sizes=EXTRA_RESOLUTIONS, workers=workers):
            for s, b in zip(EXTRA_RESOLUTIONS, batches, strict=True):
                lv = encoder.forward_intermediates(
                    b.to(device=device, dtype=torch.float16, non_blocking=True),
                    indices=list(BLOCKS), norm=False, stop_early=True,
                    output_fmt="NLC", intermediates_only=True,
                )
                tok = (sum(t.float() for t in lv) / float(len(lv))).half()
                if accs_ex[s] is None:
                    accs_ex[s] = OnlineCovAccumulator(int(tok.shape[-1]), device=device)
                accs_ex[s].update(tok)
        for s in EXTRA_RESOLUTIONS:
            acc = accs_ex[s]
            assert acc is not None
            sp, cov = acc.finalize(ev_threshold=ev_threshold)
            extra_res_stats[s] = (sp, acc.mu.cpu().contiguous(), cov)

        ex_chunks: dict[int, list[torch.Tensor]] = {s: [] for s in EXTRA_RESOLUTIONS}
        for batches in _iter_batches(test_paths, "full-frame", batch_size, sizes=EXTRA_RESOLUTIONS, workers=workers):
            for s, b in zip(EXTRA_RESOLUTIONS, batches, strict=True):
                lv = encoder.forward_intermediates(
                    b.to(device=device, dtype=torch.float16, non_blocking=True),
                    indices=list(BLOCKS), norm=False, stop_early=True,
                    output_fmt="NLC", intermediates_only=True,
                )
                tok = (sum(t.float() for t in lv) / float(len(lv))).half()
                ex_chunks[s].append(tok.cpu())
        for s in EXTRA_RESOLUTIONS:
            extra_res_test[s] = torch.cat(ex_chunks[s], dim=0)

    return {
        "main_stats": main_stats,
        "test_main": test_main,
        "extra_res_stats": extra_res_stats,
        "extra_res_test": extra_res_test,
    }


def _reconstruct_pre_qr_bases(payload: bytes, device: torch.device) -> list[torch.Tensor]:
    """Decode pre-QR basis matrices A_hat directly from an SC3B payload for Theorem M3 checking."""
    header, scales_arrays, _ = deserialize_class_bank(payload)
    out: list[torch.Tensor] = []
    for sm, arrs in zip(header["scales"], scales_arrays, strict=True):
        dim, m, codec = int(sm["dim"]), int(sm["m"]), str(sm["codec"])
        if m == 0:
            out.append(torch.zeros((dim, 0), device=device, dtype=torch.float32))
        elif codec == "fp16":
            out.append(torch.as_tensor(arrs["basis"], device=device, dtype=torch.float32))
        elif codec == "int8":
            out.append(dequantize_int8_columns(arrs["basis"], arrs["scales"], device))
        elif codec == "int4_raw":
            out.append(unpack_dequant_int4_columns(arrs["basis"], arrs["scales"], dim, device))
        elif codec == "int4_dct":
            v_hat = unpack_dequant_int4_columns(arrs["basis"], arrs["scales"], dim, device)
            c_d = dct2_matrix(dim, device=device, dtype=torch.float32)
            out.append(c_d.T @ v_hat)
        else:
            raise ValueError(f"Unknown codec: {codec}")
    return out


def _compute_post_qr_m3_summary(
    enc: dict[str, Any],
    loaded: dict[str, Any],
    covs_f64: list[torch.Tensor],
    device: torch.device,
) -> tuple[float | str, int | str]:
    """Compute mean post-QR build energy ratio and exact Theorem M3.1 bound check across scales."""
    if not enc.get("payload") or not enc.get("true_bases"):
        return "", ""
    pre_qr_bases = _reconstruct_pre_qr_bases(enc["payload"], device)
    ratios: list[float] = []
    all_hold = True
    checked_any = False

    for u_true, a_pre, head, cov_cpu in zip(
        enc["true_bases"], pre_qr_bases, loaded["heads"], covs_f64, strict=True
    ):
        if head["side"] != "minor" or head["m"] == 0:
            continue
        cov_d = 0.5 * (cov_cpu.to(device=device, dtype=torch.float64) + cov_cpu.to(device=device, dtype=torch.float64).T)
        u_s = u_true.to(device=device, dtype=torch.float64)
        q_d = head["Q"].to(device=device, dtype=torch.float64)
        a_d = a_pre.to(device=device, dtype=torch.float64)

        p_s = u_s @ u_s.T
        p_q = q_d @ q_d.T
        base_e = float((p_s * cov_d).sum().item())
        post_e = float((p_q * cov_d).sum().item())
        ratios.append(post_e / max(base_e, 1e-12))

        q_exact, _ = torch.linalg.qr(a_d, mode="reduced")
        p_q_exact = q_exact @ q_exact.T
        leak = float(((p_q_exact - p_s) * cov_d).sum().item())
        e_mat = a_d - u_s
        e_perp = e_mat - p_s @ e_mat
        sv = torch.linalg.svdvals(a_d)
        sigma_min = float(sv.min().item())
        bound = float((e_perp * (cov_d @ e_perp)).sum().clamp_min(0.0).item()) / max(sigma_min * sigma_min, 1e-18)
        tol = 1e-9 + 1e-6 * max(base_e, 1.0)
        if leak > bound + tol:
            all_hold = False
        checked_any = True

    if not checked_any:
        return "", ""
    return round(sum(ratios) / len(ratios), 4), (1 if all_hold else 0)


def _eval_scores_and_maps(
    arm: str,
    dataset: str,
    category: str,
    img_scores: torch.Tensor,
    maps: torch.Tensor,
    raw_bytes: int,
    zip_bytes: int,
    load_ms: float,
    payload_sha256: str,
    cols_392: int,
    cols_784: int,
    sides: str,
    sin_theta_max: float | str,
    orthonorm_fro_err: float | str,
    build_energy_ratio: float | str,
    m3_bound_holds: int | str,
    split: ClassSplit,
    evaluator: ExtendedLocalization,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (256, 256),
) -> dict[str, Any]:
    metrics = evaluate_predictions(
        split.labels, split.masks, img_scores, maps, device,
        evaluator=evaluator, out_size=out_size,
    )
    return {
        "backbone": "dinov2_b14",
        "dataset": dataset,
        "cls": category,
        "arm": arm,
        "kib": round(float(raw_bytes) / 1024.0, 4),
        "aupro_05_pct": round(100.0 * float(metrics["aupro_05"]), 4),
        "aupro_30_pct": round(100.0 * float(metrics["aupro_30"]), 4),
        "pixel_ap_pct": round(100.0 * float(metrics["pixel_ap"]), 4),
        "image_auroc_pct": round(100.0 * float(metrics["image_auroc"]), 4),
        "small_aupro_05_pct": (
            round(100.0 * float(metrics["small_aupro_05"]), 4)
            if metrics["small_aupro_05"] is not None
            else ""
        ),
        "zip_kib": round(float(zip_bytes) / 1024.0, 4) if zip_bytes > 0 else "",
        "load_ms": round(float(load_ms), 4),
        "cols_392": int(cols_392),
        "cols_784": int(cols_784),
        "sides": sides,
        "sin_theta_max": sin_theta_max,
        "orthonorm_fro_err": orthonorm_fro_err,
        "build_energy_ratio": build_energy_ratio,
        "m3_bound_holds": m3_bound_holds,
        "n_train": len(split.train_paths),
        "n_test": len(split.test_paths),
        "payload_sha256": payload_sha256,
    }


def _build_fp32_oracle_loaded(
    spectra: list[PCASpectrum],
    cols_per_scale: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """Construct an unquantized FP32 complement bank keeping the exact same column counts."""
    heads = []
    for sp, cap in zip(spectra, cols_per_scale, strict=True):
        side, u_true, _ = select_basis(sp, "minor", max_cols=cap, minor_strategy="contiguous")
        heads.append({
            "mu": sp.mu.to(device=device, dtype=torch.float32),
            "Q": u_true.to(device=device, dtype=torch.float32),
            "side": side,
            "dim": sp.dim,
            "m": int(u_true.shape[1]),
            "codec": "fp32_oracle",
        })
    return {"header": {"sw": [0.4, 0.6]}, "heads": heads, "load_ms": 0.0}


def compute_class_bootstrap_deltas(
    masks: np.ndarray,
    labels: np.ndarray,
    arm_maps: dict[str, np.ndarray],
    *,
    n_resamples: int = 10_000,
    fpr_cap: float = 0.05,
    seed: int = 20300,
) -> dict[str, np.ndarray]:
    """Compute exact paired image-cluster bootstrap delta vectors (pp) sharing curves & weights across arms."""
    if n_resamples <= 0 or not arm_maps:
        return {}
    valid_loc = ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1)))
    m_val = masks[valid_loc] if not valid_loc.all() else masks
    n_imgs = int(m_val.shape[0])
    if n_imgs == 0:
        return {}

    rng = np.random.default_rng(seed)
    probs = np.full(n_imgs, 1.0 / n_imgs, dtype=np.float64)
    weights = rng.multinomial(n_imgs, probs, size=n_resamples).astype(np.float64)

    aupro_by_arm: dict[str, np.ndarray] = {}
    for arm, raw_maps in arm_maps.items():
        maps_v = raw_maps[valid_loc] if not valid_loc.all() else raw_maps
        bg, tot, ov, rc = _fast_aupro_curve_per_image(m_val, maps_v, fpr_cap=fpr_cap, n_bins=512)
        aupro_by_arm[arm] = _integrate_pro_batch(bg, tot, ov, rc, weights, fpr_cap=fpr_cap)

    deltas: dict[str, np.ndarray] = {}
    for cid, arm_a, arm_b in HEADLINE_CONTRASTS:
        if arm_a in aupro_by_arm and arm_b in aupro_by_arm:
            deltas[cid] = (100.0 * (aupro_by_arm[arm_a] - aupro_by_arm[arm_b])).astype(np.float32)
    return deltas


def run_ablation_arms_for_class(
    extracted: dict[str, Any],
    split: ClassSplit,
    device: torch.device,
    *,
    groups: set[str],
    out_size: tuple[int, int] = (256, 256),
    capture_bootstrap_maps: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Run all selected ablation & baseline groups for one class."""
    spectra, mus_f64, covs_f64 = extracted["main_stats"]["mid_5_8"]
    test_tokens = extracted["test_main"]["mid_5_8"]

    evaluator = ExtendedLocalization(split.masks).on_device(device)
    rows: list[dict[str, Any]] = []
    boot_maps: dict[str, np.ndarray] = {}
    s2_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    def _maybe_store_map(arm: str, maps: torch.Tensor) -> None:
        if capture_bootstrap_maps and arm in BOOTSTRAP_ARMS:
            boot_maps[arm] = maps.detach().cpu().numpy().astype(np.float32)

    def _eval_encoded(
        arm: str,
        enc: dict[str, Any],
        tok_sub: list[torch.Tensor],
        cov_sub: list[torch.Tensor],
        *,
        method_label: str,
        c0: int,
        c1: int,
        score_kwargs: dict[str, Any] | None = None,
        cache_key: str | None = None,
        check_m3: bool = True,
    ) -> None:
        loaded = load_bank(enc["payload"], device=device, true_bases=enc["true_bases"], compute_diagnostics=True)
        if cache_key is not None:
            s2_cache[cache_key] = (enc, loaded)
        diags = loaded["diagnostics"]
        sin_max = round(max(float(d["sin_theta_max"]) for d in diags if d["sin_theta_max"] is not None), 5)
        ortho_err = round(max(float(d["orthonorm_fro_err"]) for d in diags), 6)
        zip_bytes = len(zlib.compress(enc["payload"], level=6))
        is_dct2d = "DCT2D" in method_label
        ratio, m3_ok = (
            _compute_post_qr_m3_summary(enc, loaded, cov_sub, device)
            if (check_m3 and not is_dct2d)
            else ("", "")
        )
        img_scores, maps = score_multiscale_bank(tok_sub, loaded, device, out_size=out_size, **(score_kwargs or {}))
        _maybe_store_map(arm, maps)
        rows.append(_eval_scores_and_maps(
            arm, split.dataset, split.category, img_scores, maps,
            enc["raw_bytes"], zip_bytes, loaded["load_ms"], enc["payload_sha256"],
            c0, c1, "+".join(enc["sides_per_scale"]),
            sin_max, ortho_err, ratio, m3_ok, split, evaluator, device, out_size=out_size,
        ))

    def _run_bank(
        arm: str,
        method: str,
        *,
        budget_kib: float | None,
        use_covs: bool = False,
        enc_kwargs: dict[str, Any] | None = None,
        scale_indices: tuple[int, ...] = (0, 1),
        score_kwargs: dict[str, Any] | None = None,
        cache_key: str | None = None,
        check_m3: bool = True,
    ) -> None:
        sp_sub = [spectra[i] for i in scale_indices]
        cov_sub = [covs_f64[i] for i in scale_indices]
        tok_sub = [test_tokens[i] for i in scale_indices]
        enc = encode_bank(
            sp_sub, method, budget_kib=budget_kib,
            covs=(cov_sub if use_covs else None), **(enc_kwargs or {}),
        )
        cols = enc["cols_per_scale"]
        c392 = cols[0] if 0 in scale_indices else 0
        c784 = cols[scale_indices.index(1)] if 1 in scale_indices else 0
        _eval_encoded(
            arm, enc, tok_sub, cov_sub, method_label=method,
            c0=c392, c1=c784, score_kwargs=score_kwargs, cache_key=cache_key, check_m3=check_m3,
        )

    # --- Group 1: Full-rank anchors + Rate-quality across 16..256 KiB + full ---
    if "rate_quality" in groups or "oracle" in groups or "postproc" in groups:
        needed_s2_budgets = (
            [("16k", 16.0), ("32k", 32.0), ("64k", 64.0), ("128k", 128.0), ("256k", 256.0), ("full", None)]
            if "rate_quality" in groups
            else (
                [("16k", 16.0), ("32k", 32.0), ("64k", 64.0), ("128k", 128.0)]
                if "oracle" in groups
                else [("64k", 64.0)]
            )
        )
        for tag, kib in needed_s2_budgets:
            _run_bank(f"s2_adaptive_{tag}", "Comp-LDCT-GPTQ4", budget_kib=kib, use_covs=True, cache_key=tag)

    if "rate_quality" in groups:
        _run_bank("fp16_top_full", "PCA-FP16", budget_kib=None, check_m3=False)
        _run_bank("fp16_minor_full", "Comp-FP16", budget_kib=None)

        for tag, kib in (("16k", 16.0), ("32k", 32.0), ("64k", 64.0), ("128k", 128.0), ("256k", 256.0), ("full", None)):
            _run_bank(f"int8_adaptive_{tag}", "Comp-INT8", budget_kib=kib)

        for tag, kib in (("16k", 16.0), ("32k", 32.0), ("64k", 64.0), ("128k", 128.0), ("256k", 256.0)):
            _run_bank(f"s2_top_{tag}", "PCA-LDCT-GPTQ4", budget_kib=kib, use_covs=True, check_m3=False)

        for tag, kib in (("64k", 64.0), ("128k", 128.0), ("256k", 256.0)):
            _run_bank(f"int8_top_{tag}", "PCA-INT8", budget_kib=kib, check_m3=False)

    # --- Group 2: Rotation x Quantizer component ablation ---
    if "components" in groups:
        _run_bank("raw_rtn4_64k", "Comp-RTN4", budget_kib=64.0)
        _run_bank("dct2d_rtn4_64k", "Comp-DCT2D-RTN4", budget_kib=64.0)
        _run_bank("ldct_rtn4_64k", "Comp-LDCT-RTN4", budget_kib=64.0, use_covs=True)
        _run_bank("ldct_clip4_64k", "Comp-LDCT-Clip4", budget_kib=64.0, use_covs=True)
        _run_bank("raw_gptq4_64k", "Comp-GPTQ4", budget_kib=64.0, use_covs=True)
        _run_bank("dct2d_gptq4_64k", "Comp-DCT2D-GPTQ4", budget_kib=64.0, use_covs=True)

        _run_bank("raw_rtn4_16k", "Comp-RTN4", budget_kib=16.0)
        _run_bank("ldct_rtn4_16k", "Comp-LDCT-RTN4", budget_kib=16.0, use_covs=True)
        _run_bank("ldct_clip4_16k", "Comp-LDCT-Clip4", budget_kib=16.0, use_covs=True)

        _run_bank("raw_rtn4_full", "Comp-RTN4", budget_kib=None)
        _run_bank("dct2d_rtn4_full", "Comp-DCT2D-RTN4", budget_kib=None)
        _run_bank("ldct_rtn4_full", "Comp-LDCT-RTN4", budget_kib=None, use_covs=True)

    # --- Group 3: GPTQ Hessian mechanism ablation (@64 KiB) ---
    if "hessian" in groups:
        _run_bank("gptq_h_identity_64k", "Comp-LDCT-GPTQ4", budget_kib=64.0, use_covs=True,
                  enc_kwargs={"hessian_mode": "identity"})
        _run_bank("gptq_h_diag_64k", "Comp-LDCT-GPTQ4", budget_kib=64.0, use_covs=True,
                  enc_kwargs={"hessian_mode": "diag"})
        _run_bank("gptq_h_interp05_64k", "Comp-LDCT-GPTQ4", budget_kib=64.0, use_covs=True,
                  enc_kwargs={"hessian_mode": "interp", "offdiag_lambda": 0.5})
        _run_bank("ldct_clip4_diagw_64k", "Comp-LDCT-Clip4", budget_kib=64.0, use_covs=True,
                  enc_kwargs={"s1_diag_weighted": True})

    # --- Group 4: Full scale-fusion sweep, blur, mtop, and 1-scale controls (@64 KiB) ---
    if "postproc" in groups:
        enc64, loaded64 = s2_cache["64k"]
        c392, c784 = enc64["cols_per_scale"]
        sides64 = "+".join(enc64["sides_per_scale"])
        zip64 = len(zlib.compress(enc64["payload"], level=6))
        for arm, skw in (
            ("s2_64k_fusion_20_80", {"scale_weights": (0.2, 0.8)}),
            ("s2_64k_fusion_30_70", {"scale_weights": (0.3, 0.7)}),
            ("s2_64k_fusion_50_50", {"scale_weights": (0.5, 0.5)}),
            ("s2_64k_fusion_60_40", {"scale_weights": (0.6, 0.4)}),
            ("s2_64k_fusion_70_30", {"scale_weights": (0.7, 0.3)}),
            ("s2_64k_blur_none", {"blur_mode": "none"}),
            ("s2_64k_blur_box3", {"blur_mode": "box3"}),
            ("s2_64k_blur_gauss25", {"blur_mode": "gaussian_k25_s4"}),
            ("s2_64k_mtop_0.5pct", {"mtop_frac": 0.005}),
            ("s2_64k_mtop_2.0pct", {"mtop_frac": 0.02}),
        ):
            img_scores, maps = score_multiscale_bank(test_tokens, loaded64, device, out_size=out_size, **skw)
            _maybe_store_map(arm, maps)
            rows.append(_eval_scores_and_maps(
                arm, split.dataset, split.category, img_scores, maps,
                enc64["raw_bytes"], zip64, loaded64["load_ms"], enc64["payload_sha256"],
                c392, c784, sides64, "", "", "", "", split, evaluator, device, out_size=out_size,
            ))

        _run_bank("s2_64k_single_784", "Comp-LDCT-GPTQ4", budget_kib=64.0, use_covs=True, scale_indices=(1,))
        _run_bank("s2_64k_single_392", "Comp-LDCT-GPTQ4", budget_kib=64.0, use_covs=True, scale_indices=(0,))

    # --- Group 5: Column selection & budget split (@64 & 128 KiB) ---
    if "allocation" in groups:
        _run_bank("s2_64k_strided", "Comp-LDCT-GPTQ4", budget_kib=64.0, use_covs=True,
                  enc_kwargs={"minor_strategy": "strided"})
        _run_bank("s2_64k_rank_prop", "Comp-LDCT-GPTQ4", budget_kib=64.0, use_covs=True,
                  enc_kwargs={"allocation_mode": "rank_proportional"})
        enc_w64 = encode_int4_weighted_byte_split(spectra, covs_f64, budget_kib=64.0, split_weights=(0.4, 0.6))
        _eval_encoded(
            "s2_64k_bytesplit_40_60", enc_w64, test_tokens, covs_f64,
            method_label="Comp-LDCT-GPTQ4", c0=enc_w64["cols_per_scale"][0], c1=enc_w64["cols_per_scale"][1],
        )

        _run_bank("s2_128k_strided", "Comp-LDCT-GPTQ4", budget_kib=128.0, use_covs=True,
                  enc_kwargs={"minor_strategy": "strided"})
        _run_bank("s2_128k_rank_prop", "Comp-LDCT-GPTQ4", budget_kib=128.0, use_covs=True,
                  enc_kwargs={"allocation_mode": "rank_proportional"})
        enc_w128 = encode_int4_weighted_byte_split(spectra, covs_f64, budget_kib=128.0, split_weights=(0.4, 0.6))
        _eval_encoded(
            "s2_128k_bytesplit_40_60", enc_w128, test_tokens, covs_f64,
            method_label="Comp-LDCT-GPTQ4", c0=enc_w128["cols_per_scale"][0], c1=enc_w128["cols_per_scale"][1],
        )

    # --- Group 6: Unquantized FP32 ceiling (same columns as Comp-LDCT-GPTQ4) ---
    if "oracle" in groups:
        for tag in ("16k", "32k", "64k", "128k"):
            enc_ref, _ = s2_cache[tag]
            cols = enc_ref["cols_per_scale"]
            oracle_loaded = _build_fp32_oracle_loaded(spectra, cols, device)
            fp32_bytes = sum(4 * (sp.dim * c + sp.dim) for sp, c in zip(spectra, cols, strict=True))
            img_scores, maps = score_multiscale_bank(test_tokens, oracle_loaded, device, out_size=out_size)
            _maybe_store_map(f"fp32_oracle_{tag}", maps)
            rows.append(_eval_scores_and_maps(
                f"fp32_oracle_{tag}", split.dataset, split.category, img_scores, maps,
                fp32_bytes, 0, 0.0, "oracle_fp32", cols[0], cols[1],
                "minor+minor", 0.0, 0.0, 1.0, 1, split, evaluator, device, out_size=out_size,
            ))

    # --- Group 7: Same-feature baselines (RP-PCA-Tight-FP16 + Gaussian ceiling/floors) ---
    if "baselines" in groups:
        for tag, kib in (("64k", 64.0), ("128k", 128.0), ("256k", 256.0)):
            rp = encode_and_load_rp_pca_tight(mus_f64, covs_f64, budget_kib=kib, device=device)
            img_scores, maps = score_rp_pca_bank(test_tokens, rp, device, out_size=out_size)
            arm = f"rp_pca_tight_{tag}"
            _maybe_store_map(arm, maps)
            zip_b = len(zlib.compress(rp["payload"], level=6))
            rows.append(_eval_scores_and_maps(
                arm, split.dataset, split.category, img_scores, maps,
                rp["raw_bytes"], zip_b, rp["load_ms"], rp["payload_sha256"],
                rp["cols_per_scale"][0], rp["cols_per_scale"][1],
                "+".join(rp["sides_per_scale"]), "", "", "", "",
                split, evaluator, device, out_size=out_size,
            ))

        for arm, kind in (
            ("mahalanobis_lw_full", "mahalanobis"),
            ("diag_gauss_lw_6k", "diag_gauss"),
            ("mean_only_3k", "mean_only"),
        ):
            img_scores, maps, raw_b = score_gaussian_baseline(
                test_tokens, mus_f64, covs_f64, kind=kind, device=device, out_size=out_size,
            )
            rows.append(_eval_scores_and_maps(
                arm, split.dataset, split.category, img_scores, maps,
                raw_b, 0, 0.0, kind, 0, 0, kind, "", "", "", "",
                split, evaluator, device, out_size=out_size,
            ))

    # --- Group 8: Multi-resolution sweep (224, 392, 518, 784 single & paired) ---
    if "resolutions" in groups and extracted["extra_res_stats"]:
        sp_by_res: dict[int, PCASpectrum] = {
            392: spectra[0], 784: spectra[1],
            **{r: extracted["extra_res_stats"][r][0] for r in EXTRA_RESOLUTIONS},
        }
        cov_by_res: dict[int, torch.Tensor] = {
            392: covs_f64[0], 784: covs_f64[1],
            **{r: extracted["extra_res_stats"][r][2] for r in EXTRA_RESOLUTIONS},
        }
        tok_by_res: dict[int, torch.Tensor] = {
            392: test_tokens[0], 784: test_tokens[1],
            **extracted["extra_res_test"],
        }

        res_configs: list[tuple[str, tuple[int, ...], str, float | None, bool, bool]] = [
            ("res_224_s2_64k", (224,), "Comp-LDCT-GPTQ4", 64.0, True, True),
            ("res_224_fp16_full", (224,), "PCA-FP16", None, False, False),
            ("res_518_s2_64k", (518,), "Comp-LDCT-GPTQ4", 64.0, True, True),
            ("res_518_fp16_full", (518,), "PCA-FP16", None, False, False),
            ("res_224_392_s2_64k", (224, 392), "Comp-LDCT-GPTQ4", 64.0, True, True),
            ("res_224_392_fp16_full", (224, 392), "PCA-FP16", None, False, False),
            ("res_224_518_s2_64k", (224, 518), "Comp-LDCT-GPTQ4", 64.0, True, True),
            ("res_392_518_s2_64k", (392, 518), "Comp-LDCT-GPTQ4", 64.0, True, True),
            ("res_392_518_fp16_full", (392, 518), "PCA-FP16", None, False, False),
            ("res_518_784_s2_64k", (518, 784), "Comp-LDCT-GPTQ4", 64.0, True, True),
            ("res_518_784_fp16_full", (518, 784), "PCA-FP16", None, False, False),
        ]
        for arm, r_tuple, method, kib, use_covs, chk_m3 in res_configs:
            sp_r = [sp_by_res[r] for r in r_tuple]
            cov_r = [cov_by_res[r] for r in r_tuple]
            tok_r = [tok_by_res[r] for r in r_tuple]
            enc = encode_bank(sp_r, method, budget_kib=kib, covs=(cov_r if use_covs else None))
            cols = enc["cols_per_scale"]
            _eval_encoded(
                arm, enc, tok_r, cov_r, method_label=method,
                c0=cols[0], c1=(cols[1] if len(cols) > 1 else 0), check_m3=chk_m3,
            )

    # --- Group 9: DINOv2 block-depth sweep (early 1..4, mid+ 5..9, late 8..11) ---
    if "blocks" in groups:
        for bg in ("early_1_4", "midplus_5_9", "late_8_11"):
            if bg not in extracted["main_stats"]:
                continue
            sp_b, _, cov_b = extracted["main_stats"][bg]
            tok_b = extracted["test_main"][bg]
            for suffix, method, kib, use_covs, chk_m3 in (
                ("s2_64k", "Comp-LDCT-GPTQ4", 64.0, True, True),
                ("ldct_rtn4_64k", "Comp-LDCT-RTN4", 64.0, True, True),
                ("fp16_full", "PCA-FP16", None, False, False),
            ):
                arm = f"blk_{bg}_{suffix}"
                # Early blocks can occasionally have k_top <= k_minor; force minor side if Comp-* is requested
                ek = {"side_mode": "minor"} if method.startswith("Comp-") else {}
                enc = encode_bank(sp_b, method, budget_kib=kib, covs=(cov_b if use_covs else None), **ek)
                cols = enc["cols_per_scale"]
                _eval_encoded(
                    arm, enc, tok_b, cov_b, method_label=method,
                    c0=cols[0], c1=cols[1], check_m3=chk_m3,
                )

    return rows, boot_maps


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def rebuild_dataset_csvs(out_dir: Path, dataset: str) -> list[dict[str, Any]]:
    """Aggregate all completed per-class checkpoints for ``dataset`` into atomic CSVs."""
    ckpt_dir = out_dir / "checkpoints" / dataset
    if not ckpt_dir.is_dir():
        return []
    cats = MVTEC_CATEGORIES if dataset == "mvtec_ad" else VISA_CATEGORIES
    order = {c: i for i, c in enumerate(cats)}
    ckpts = sorted(ckpt_dir.glob("*.json"), key=lambda p: order.get(p.stem, 999))
    all_rows: list[dict[str, Any]] = []
    for p in ckpts:
        doc = json.loads(p.read_text(encoding="utf-8"))
        all_rows.extend(doc["rows"])
    if all_rows:
        _atomic_write_csv(out_dir / f"ablation_100pct_{dataset}.csv", all_rows, PRIMARY_CSV_COLS)
        _atomic_write_csv(out_dir / f"ablation_100pct_{dataset}_detailed.csv", all_rows, DETAILED_CSV_COLS)
    return all_rows


def _build_class_level_stats(out_dir: Path, mv_rows: list[dict[str, Any]], vi_rows: list[dict[str, Any]]) -> None:
    """Compute stratified class-level BCa 95% CI, sign-flip p-values, Holm-Bonferroni, and W/T/L."""
    by_ds_arm: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in mv_rows + vi_rows:
        by_ds_arm[(r["dataset"], r["arm"])][r["cls"]] = r

    stat_rows: list[dict[str, Any]] = []
    p_map: dict[str, float] = {}
    for cid, arm_a, arm_b in HEADLINE_CONTRASTS:
        mv_cats = sorted(set(by_ds_arm[("mvtec_ad", arm_a)]) & set(by_ds_arm[("mvtec_ad", arm_b)]))
        vi_cats = sorted(set(by_ds_arm[("visa", arm_a)]) & set(by_ds_arm[("visa", arm_b)]))
        deltas_by_stratum: dict[str, dict[str, float]] = {}
        if mv_cats:
            deltas_by_stratum["mvtec_ad"] = {
                c: float(by_ds_arm[("mvtec_ad", arm_a)][c]["aupro_05_pct"])
                - float(by_ds_arm[("mvtec_ad", arm_b)][c]["aupro_05_pct"])
                for c in mv_cats
            }
        if vi_cats:
            deltas_by_stratum["visa"] = {
                c: float(by_ds_arm[("visa", arm_a)][c]["aupro_05_pct"])
                - float(by_ds_arm[("visa", arm_b)][c]["aupro_05_pct"])
                for c in vi_cats
            }
        total_n = len(mv_cats) + len(vi_cats)
        if total_n < 2 or not deltas_by_stratum:
            continue

        inf = stratified_class_level_inference(
            deltas_by_stratum, n_resamples=10_000, tie_margin_pp=0.50, seed=20308,
        )
        p_map[cid] = float(inf["signflip_p_two_sided"])
        stat_rows.append({
            "contrast": cid,
            "arm_a": arm_a,
            "arm_b": arm_b,
            "n_classes": inf["n_classes_total"],
            "mean_delta_pp": round(inf["obs_weighted_mean_pp"], 3),
            "bca_low_pp": round(inf["bca_ci95_low_pp"], 3),
            "bca_high_pp": round(inf["bca_ci95_high_pp"], 3),
            "signflip_p": round(inf["signflip_p_two_sided"], 5),
            "holm_p": 0.0,
            "wtl": f"{inf['wins_gt_margin']}/{inf['ties_within_margin']}/{inf['losses_lt_neg_margin']}",
            "best_class": inf["best_class"],
            "worst_class": inf["worst_class"],
        })

    if not stat_rows:
        return
    holm = holm_bonferroni_adjust(p_map)
    for r in stat_rows:
        r["holm_p"] = round(holm[r["contrast"]], 5)

    cols = list(stat_rows[0].keys())
    _atomic_write_csv(out_dir / "stats_class_level_100pct.csv", stat_rows, cols)
    lines = [
        "# Class-Level Statistical Contrasts (100% Train, Full-Frame, AUPRO@5)",
        "",
        "| Contrast | A vs B | n | Mean A - B (pp) | BCa 95% CI | Sign-flip p | Holm p | W/T/L (+/-0.50) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in stat_rows:
        lines.append(
            f"| `{r['contrast']}` | `{r['arm_a']}` vs `{r['arm_b']}` | {r['n_classes']} | "
            f"{r['mean_delta_pp']:+.3f} | [{r['bca_low_pp']:+.3f}, {r['bca_high_pp']:+.3f}] | "
            f"{r['signflip_p']:.4f} | {r['holm_p']:.4f} | {r['wtl']} |"
        )
    _atomic_write_text(out_dir / "stats_class_level_100pct.md", "\n".join(lines) + "\n")


def _verdict_050(lo: float, hi: float, margin: float = 0.50) -> str:
    if lo > margin:
        return "WIN"
    if hi < -margin:
        return "LOSS"
    if lo >= -margin and hi <= margin:
        return "EQUIV"
    return "INCONC"


def _build_paired_bootstrap_summary(out_dir: Path) -> None:
    """Combine per-class paired image-cluster bootstrap delta vectors into Dev-27 equal-dataset CIs."""
    boot_root = out_dir / "bootstrap"
    if not boot_root.is_dir():
        return
    by_ds_cid: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for ds in ("mvtec_ad", "visa"):
        d = boot_root / ds
        if not d.is_dir():
            continue
        for npz_p in sorted(d.glob("*.npz")):
            z = np.load(npz_p)
            for cid in z.files:
                by_ds_cid[(ds, cid)].append(z[cid].astype(np.float64))

    rows: list[dict[str, Any]] = []
    for cid, arm_a, arm_b in HEADLINE_CONTRASTS:
        mv_vecs = by_ds_cid.get(("mvtec_ad", cid), [])
        vi_vecs = by_ds_cid.get(("visa", cid), [])
        if not mv_vecs and not vi_vecs:
            continue
        mv_macro = np.nanmean(np.stack(mv_vecs, axis=0), axis=0) if mv_vecs else None
        vi_macro = np.nanmean(np.stack(vi_vecs, axis=0), axis=0) if vi_vecs else None
        if mv_macro is not None and vi_macro is not None:
            combined = 0.5 * (mv_macro + vi_macro)
        else:
            combined = mv_macro if mv_macro is not None else vi_macro
        valid = combined[np.isfinite(combined)]
        if valid.size == 0:
            continue
        mean_pp = float(np.mean(valid))
        lo = float(np.percentile(valid, 2.5))
        hi = float(np.percentile(valid, 97.5))
        rows.append({
            "contrast": cid,
            "arm_a": arm_a,
            "arm_b": arm_b,
            "n_mvtec": len(mv_vecs),
            "n_visa": len(vi_vecs),
            "n_resamples": int(valid.size),
            "boot_mean_pp": round(mean_pp, 3),
            "ci95_low_pp": round(lo, 3),
            "ci95_high_pp": round(hi, 3),
            "verdict_050pp": _verdict_050(lo, hi, 0.50),
        })

    if not rows:
        return
    _atomic_write_csv(out_dir / "bootstrap_dev27_100pct.csv", rows, list(rows[0].keys()))
    lines = [
        "# Paired Image-Cluster Bootstrap Contrasts (100% Train, Full-Frame, AUPRO@5, +/-0.50 pp margin)",
        "",
        "| Contrast | A vs B | MVTec / VisA | Boot Delta (pp) | 95% CI (pp) | Verdict |",
        "| :--- | :--- | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['contrast']}` | `{r['arm_a']}` vs `{r['arm_b']}` | {r['n_mvtec']}/{r['n_visa']} | "
            f"{r['boot_mean_pp']:+.3f} | [{r['ci95_low_pp']:+.3f}, {r['ci95_high_pp']:+.3f}] | **{r['verdict_050pp']}** |"
        )
    _atomic_write_text(out_dir / "bootstrap_dev27_100pct.md", "\n".join(lines) + "\n")


def rebuild_summary(out_dir: Path) -> None:
    """Build equal-dataset Dev-27 summary, class-level stats, and paired bootstrap tables."""
    mv_rows = rebuild_dataset_csvs(out_dir, "mvtec_ad")
    vi_rows = rebuild_dataset_csvs(out_dir, "visa")
    if not mv_rows and not vi_rows:
        return

    by_arm_ds: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    arm_order: list[str] = []
    for r in mv_rows + vi_rows:
        arm = r["arm"]
        if arm not in arm_order:
            arm_order.append(arm)
        by_arm_ds[(arm, r["dataset"])].append(r)

    def _mean(rs: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(r[key]) for r in rs if r.get(key) not in ("", None)]
        return (sum(vals) / len(vals)) if vals else None

    summary_rows: list[dict[str, Any]] = []
    for arm in arm_order:
        mv = by_arm_ds.get((arm, "mvtec_ad"), [])
        vi = by_arm_ds.get((arm, "visa"), [])

        def _eq(key: str) -> float | None:
            a, b = _mean(mv, key), _mean(vi, key)
            if a is not None and b is not None:
                return 0.5 * (a + b)
            return a if a is not None else b

        mv_au = _mean(mv, "aupro_05_pct")
        vi_au = _mean(vi, "aupro_05_pct")
        m3_vals = [int(r["m3_bound_holds"]) for r in mv + vi if r.get("m3_bound_holds") in (0, 1, "0", "1")]
        m3_str = f"{sum(m3_vals)}/{len(m3_vals)}" if m3_vals else ""

        def _fmt(v: float | None, dec: int = 2) -> str:
            return "" if v is None else f"{v:.{dec}f}"

        summary_rows.append({
            "arm": arm,
            "n_mvtec": len(mv),
            "n_visa": len(vi),
            "kib": _fmt(_eq("kib")),
            "zip_kib": _fmt(_eq("zip_kib")),
            "mvtec_aupro05": _fmt(mv_au),
            "visa_aupro05": _fmt(vi_au),
            "dev27_aupro05": _fmt(_eq("aupro_05_pct")),
            "dev27_small_aupro05": _fmt(_eq("small_aupro_05_pct")),
            "dev27_aupro30": _fmt(_eq("aupro_30_pct")),
            "dev27_pixel_ap": _fmt(_eq("pixel_ap_pct")),
            "dev27_image_auroc": _fmt(_eq("image_auroc_pct")),
            "build_energy_ratio": _fmt(_eq("build_energy_ratio"), 3),
            "m3_holds": m3_str,
        })

    _atomic_write_csv(out_dir / "summary_dev27_100pct.csv", summary_rows, list(summary_rows[0].keys()))

    lines = [
        "# SC203 100%-Train Full-Frame (256x256) Extended Ablation & Baseline Summary",
        "",
        "| Arm | n (MV/Vi) | KiB | MVTec AUPRO@5 | VisA AUPRO@5 | Dev-27 AUPRO@5 | Small-AUPRO@5 | Pixel AP | I-AUROC | Leakage | M3 |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['arm']}` | {r['n_mvtec']}/{r['n_visa']} | {r['kib']} | "
            f"{r['mvtec_aupro05']} | {r['visa_aupro05']} | {r['dev27_aupro05']} | "
            f"{r['dev27_small_aupro05']} | {r['dev27_pixel_ap']} | {r['dev27_image_auroc']} | "
            f"{r['build_energy_ratio']} | {r['m3_holds']} |"
        )
    _atomic_write_text(out_dir / "summary_dev27_100pct.md", "\n".join(lines) + "\n")

    _build_class_level_stats(out_dir, mv_rows, vi_rows)
    _build_paired_bootstrap_summary(out_dir)


def run_smoke_test(out_dir: Path, groups: set[str], bootstrap_resamples: int) -> int:
    """Fast CPU synthetic end-to-end test covering all 87 arms, M3 checks, stats, and bootstrap."""
    from lasq_ad.synthetic import make_tokens

    device = torch.device("cpu")
    print(f"[smoke-test] Running synthetic 100% ablation pipeline on CPU -> {out_dir}")
    for ds, cat in (("mvtec_ad", "bottle"), ("mvtec_ad", "cable"), ("visa", "candle"), ("visa", "pcb1")):
        seed_off = sum(ord(c) for c in cat) % 50
        main_stats: dict[str, tuple[list[PCASpectrum], list[torch.Tensor], list[torch.Tensor]]] = {}
        test_main: dict[str, list[torch.Tensor]] = {}
        active_bgs = list(DINO_BLOCK_GROUPS.keys()) if "blocks" in groups else ["mid_5_8"]
        for bg_i, bg in enumerate(active_bgs):
            build = make_tokens(64, n_images=50, grids=(4, 8), seed=1 + seed_off + 7 * bg_i)
            test = make_tokens(64, n_images=8, grids=(4, 8), seed=2 + seed_off + 7 * bg_i, anomaly_strength=3.0)
            sps, mus, covs = [], [], []
            for t in build:
                acc = OnlineCovAccumulator(64, device=device)
                for i in range(0, t.shape[0], 10):
                    acc.update(t[i : i + 10])
                sp, cov = acc.finalize(ev_threshold=0.99)
                sps.append(sp)
                mus.append(acc.mu.cpu())
                covs.append(cov)
            main_stats[bg] = (sps, mus, covs)
            test_main[bg] = test

        extra_res_stats: dict[int, tuple[PCASpectrum, torch.Tensor, torch.Tensor]] = {}
        extra_res_test: dict[int, torch.Tensor] = {}
        if "resolutions" in groups:
            for r_i, (r, g) in enumerate(((224, 4), (518, 6))):
                b_tok = make_tokens(64, n_images=50, grids=(g,), seed=101 + seed_off + r_i)[0]
                t_tok = make_tokens(64, n_images=8, grids=(g,), seed=201 + seed_off + r_i, anomaly_strength=3.0)[0]
                acc = OnlineCovAccumulator(64, device=device)
                acc.update(b_tok)
                sp, cov = acc.finalize(ev_threshold=0.99)
                extra_res_stats[r] = (sp, acc.mu.cpu(), cov)
                extra_res_test[r] = t_tok

        extracted = {
            "main_stats": main_stats,
            "test_main": test_main,
            "extra_res_stats": extra_res_stats,
            "extra_res_test": extra_res_test,
        }
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        masks = np.zeros((8, 64, 64), dtype=bool)
        masks[4:, 4:20, 4:20] = True
        split = ClassSplit(
            dataset=ds, category=cat,
            train_paths=[Path(f"train_{i}.png") for i in range(50)],
            test_paths=[Path(f"test_{i}.png") for i in range(8)],
            labels=labels, masks=masks,
        )
        rows, boot_maps = run_ablation_arms_for_class(
            extracted, split, device,
            groups=groups, out_size=(64, 64), capture_bootstrap_maps=(bootstrap_resamples > 0),
        )
        _atomic_write_json(
            out_dir / "checkpoints" / ds / f"{cat}.json",
            {"dataset": ds, "category": cat, "rows": rows},
        )
        if bootstrap_resamples > 0 and boot_maps:
            deltas = compute_class_bootstrap_deltas(
                split.masks, split.labels, boot_maps, n_resamples=bootstrap_resamples, seed=20300 + seed_off,
            )
            bpath = out_dir / "bootstrap" / ds / f"{cat}.npz"
            bpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(bpath, **deltas)
        print(f"[smoke-test] {ds}/{cat}: {len(rows)} arms completed")

    rebuild_summary(out_dir)
    print(f"[smoke-test] Summary written to {out_dir / 'summary_dev27_100pct.md'}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LASQ-AD 100%-train full-frame complete ablation runner")
    ap.add_argument("--repo-dir", "--sc203-repo", dest="repo_dir", type=Path, default=None, help="Path containing the lasq_ad package")
    ap.add_argument("--datasets", nargs="+", choices=["mvtec_ad", "visa"], default=["mvtec_ad", "visa"])
    ap.add_argument("--categories", nargs="+", default=None, help="Optional subset of categories to run")
    ap.add_argument("--mvtec-root", type=Path, default=None, help="MVTec AD root (auto-discovered if omitted)")
    ap.add_argument("--visa-root", type=Path, default=None, help="VisA root (auto-discovered if omitted)")
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs/ablation_100pct"))
    ap.add_argument(
        "--groups", nargs="+", choices=["all", *ALL_GROUPS], default=["all"],
        help="Ablation groups to run (default: all)",
    )
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=8, help="DINOv2 extraction batch size (default: 8)")
    ap.add_argument("--workers", type=int, default=4, help="Image loading thread workers")
    ap.add_argument("--bootstrap-resamples", type=int, default=10_000, help="Paired image-cluster bootstrap resamples (0 disables)")
    ap.add_argument("--no-bootstrap", action="store_true", help="Disable paired image-cluster bootstrap")
    ap.add_argument("--no-resume", action="store_true", help="Re-run even if per-class checkpoints exist")
    ap.add_argument("--strict-counts", action="store_true", help="Fail if total train count differs from official 100% split")
    ap.add_argument("--summarize-only", action="store_true", help="Only rebuild CSV/MD/stat summaries from existing checkpoints")
    ap.add_argument("--smoke-test", action="store_true", help="Run fast synthetic CPU test of the full pipeline")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.repo_dir is not None:
        repo_path = str(args.repo_dir.resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
    groups = set(ALL_GROUPS) if "all" in args.groups else set(args.groups)
    n_boot = 0 if args.no_bootstrap else int(args.bootstrap_resamples)

    if args.smoke_test:
        return run_smoke_test(args.out_dir, groups, min(n_boot, 200) if n_boot > 0 else 0)

    if args.summarize_only:
        rebuild_summary(args.out_dir)
        print(f"Rebuilt summaries in {args.out_dir}")
        return 0

    device = torch.device(args.device)
    search_roots = [Path("./datasets"), Path.cwd(), Path.cwd().parent]

    roots: dict[str, Path] = {}
    for ds in args.datasets:
        if ds == "mvtec_ad":
            root = args.mvtec_root or find_mvtec_root(search_roots)
            if root is None:
                raise FileNotFoundError("MVTec AD not found. Pass --mvtec-root or place MVTec AD under ./datasets.")
            roots[ds] = root
        else:
            root = args.visa_root or find_visa_root(search_roots)
            if root is None:
                raise FileNotFoundError("VisA not found. Pass --visa-root or place VisA under ./datasets.")
            roots[ds] = root

    need_blocks = "blocks" in groups
    need_resolutions = "resolutions" in groups
    max_block = 11 if need_blocks else 8

    print(f"Device: {device} | CUDA available: {torch.cuda.is_available()}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print(
        f"Groups: {sorted(groups)} | max_block={max_block} | extra_res={EXTRA_RESOLUTIONS if need_resolutions else ()} "
        f"| bs={args.batch_size} | boot={n_boot} | out={args.out_dir}",
        flush=True,
    )
    for ds, r in roots.items():
        print(f"Dataset {ds}: {r}", flush=True)

    train_count_report: dict[str, Any] = {}
    for ds in args.datasets:
        if args.categories is None:
            per_cat = count_train_images(ds, roots[ds])
            tot = sum(per_cat.values())
            expected = EXPECTED_OFFICIAL_TRAIN_TOTALS[ds]
            train_count_report[ds] = {"observed": tot, "expected": expected, "matches_official": tot == expected}
            status = "MATCH" if tot == expected else "MISMATCH"
            print(f"[{ds}] Official 100% train count check: {tot} vs expected {expected} ({status})", flush=True)
            if args.strict_counts and tot != expected:
                raise RuntimeError(f"Train count mismatch for {ds}: {tot} != {expected}")

    t_start = perf_counter()
    print(f"Loading frozen DINOv2-B/14-reg4 (blocks 0..{max_block}, FP16)...", flush=True)
    encoder = load_dinov2_encoder(arch="b14", device=device, max_block=max_block)

    for ds in args.datasets:
        all_cats = list(MVTEC_CATEGORIES if ds == "mvtec_ad" else VISA_CATEGORIES)
        cats = [c for c in all_cats if args.categories is None or c in args.categories]
        loader = load_mvtec_category if ds == "mvtec_ad" else load_visa_category

        for idx, cat in enumerate(cats, 1):
            ckpt_path = args.out_dir / "checkpoints" / ds / f"{cat}.json"
            boot_path = args.out_dir / "bootstrap" / ds / f"{cat}.npz"
            if ckpt_path.is_file() and (n_boot == 0 or boot_path.is_file()) and not args.no_resume:
                print(f"[{ds} {idx}/{len(cats)}] {cat}: checkpoint exists, skipping (resume)", flush=True)
                continue

            t0 = perf_counter()
            split = loader(roots[ds], cat, mask_size=(256, 256))
            print(
                f"[{ds} {idx}/{len(cats)}] {cat}: train={len(split.train_paths)}, "
                f"test={len(split.test_paths)} (defects={int(split.labels.sum())}) ...",
                flush=True,
            )

            extracted = extract_single_pass_train_and_test(
                split.train_paths, split.test_paths, encoder, device,
                need_blocks=need_blocks, need_resolutions=need_resolutions,
                batch_size=args.batch_size, workers=args.workers, ev_threshold=0.99,
            )
            t_ext = perf_counter() - t0

            rows, boot_maps = run_ablation_arms_for_class(
                extracted, split, device,
                groups=groups, out_size=(256, 256), capture_bootstrap_maps=(n_boot > 0),
            )
            t_eval = perf_counter() - t0 - t_ext

            t_boot = 0.0
            if n_boot > 0 and boot_maps:
                tb0 = perf_counter()
                cat_seed = 20300 + (0 if ds == "mvtec_ad" else 1000) + all_cats.index(cat)
                deltas = compute_class_bootstrap_deltas(
                    split.masks, split.labels, boot_maps, n_resamples=n_boot, seed=cat_seed,
                )
                boot_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(boot_path, **deltas)
                t_boot = perf_counter() - tb0

            _atomic_write_json(ckpt_path, {
                "dataset": ds,
                "category": cat,
                "n_train": len(split.train_paths),
                "n_test": len(split.test_paths),
                "timing_s": {
                    "extract_and_pca": round(t_ext, 2),
                    "arms_eval": round(t_eval, 2),
                    "bootstrap": round(t_boot, 2),
                },
                "rows": rows,
            })
            rebuild_dataset_csvs(args.out_dir, ds)

            s2_64 = next((r for r in rows if r["arm"] == "s2_adaptive_64k"), None)
            rp_64 = next((r for r in rows if r["arm"] == "rp_pca_tight_64k"), None)
            fp16 = next((r for r in rows if r["arm"] == "fp16_top_full"), None)
            msg = (
                f"  done in {perf_counter() - t0:.1f}s "
                f"(extract+PCA {t_ext:.1f}s, {len(rows)} arms {t_eval:.1f}s, boot {t_boot:.1f}s)"
            )
            if s2_64 is not None:
                msg += f" | s2@64k={s2_64['aupro_05_pct']:.2f}"
            if rp_64 is not None:
                msg += f" | rppca@64k={rp_64['aupro_05_pct']:.2f}"
            if fp16 is not None:
                msg += f" | fp16={fp16['aupro_05_pct']:.2f}"
            print(msg, flush=True)

            del extracted, split, rows, boot_maps
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    rebuild_summary(args.out_dir)

    meta = {
        "protocol": "100pct_official_train_full_frame_256x256_zero_guesswork",
        "backbone": "dinov2_b14",
        "default_scales": list(SIZES),
        "extra_scales": list(EXTRA_RESOLUTIONS) if need_resolutions else [],
        "block_groups": {k: list(v) for k, v in DINO_BLOCK_GROUPS.items()} if need_blocks else {"mid_5_8": list(BLOCKS)},
        "preprocessing": "full-frame",
        "eval_size": [256, 256],
        "batch_size": args.batch_size,
        "bootstrap_resamples": n_boot,
        "groups": sorted(groups),
        "datasets": args.datasets,
        "train_count_report": train_count_report,
        "elapsed_sec": round(perf_counter() - t_start, 2),
        "env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "pid": os.getpid(),
        },
    }
    _atomic_write_json(args.out_dir / f"run_metadata_{'_'.join(args.datasets)}.json", meta)
    print(f"All requested datasets finished in {(perf_counter() - t_start) / 60.0:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
