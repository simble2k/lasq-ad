r"""
Kaggle GPU T4 x2 (auto-parallel) / T4 x1 script for Tier 5 GPTQ Optimality, Stronger RTN,
Oracle-Surpass Mechanism, and Low-Sample Covariance Stability on Dev-27
(MVTec AD 15 + VisA 12, 100%-train, full-frame, 256x256 exact protocol — ZERO touch on Real-IAD).

Covers ALL 6 Dev-27 robustness experiments in ONE single DINOv2-B/14 forward pass per class:
  A. Stronger RTN baselines vs. GPTQ (exact byte-matched budgets @ 16 KiB 4-bit & 64 KiB 3-bit, + 64 KiB 4-bit):
       - Symmetric peak RTN (parity anchor)
       - Fine 56-grid MSE-optimal clipped RTN (0 extra bytes)
       - diag(H_gamma)-weighted MSE-optimal clipped RTN (0 extra bytes)
       - Asymmetric min-max RTN (+2 B/col FP16 min offset -> budget-matched column count)
       - Group-wise RTN (group_size=64, 12 FP16 scales/col = +22 B/col -> budget-matched column count)
  B. 1-Pass GPTQ vs. Multi-Pass Exact Coordinate Descent (10 passes on tr(Delta^T H_gamma Delta)):
       - At 16 KiB 4-bit, 64 KiB 3-bit, and 64 KiB 2-bit:
         GPTQ (1-pass), GPTQ + CD10, RTN + CD10 (logs exact objective tr(Delta^T H_g Delta),
         post-QR ratio, AUPRO@5%, Pixel AP, I-AUROC, cd_passes_used, and encode_ms).
  C. Exact Projected Hessian (I - P_m) C_s (I - P_m) vs. Full C_s (Section 3.2 theory check @ 64 & 16 KiB).
  D. 16 KiB Damping gamma sensitivity ({0, 1e-4, 1e-3, 1e-2, 0.1, 1.0}), Off-diagonal sweep
     (lambda in {0.25, 0.50, 0.75}), plus missing 3-bit & 2-bit RTN @ 16 KiB (completing Table 7).
  E. Solving the "+0.8 pp above FP32 Oracle at 16 KiB" mystery:
       - Compares contiguous vs. strided 16-col FP32 oracle, GPTQ, and RTN
       - Logs exact 3-region spectral mass & normal-energy decomposition of decoded Q onto
         [Principal U_k | Dropped Complement U_{perp \ m} | Kept Complement U_m]
       - Logs test-time pixel defect-to-normal score ratio (pixel_snr).
  F. Low-Sample / Few-Shot Covariance Stability (N in {10, 20, 50} normal train images x 3 seeds {0,1,2}):
       - Accumulated during the SAME single streaming train pass (ZERO extra DINOv2 forward passes!)
       - Evaluates GPTQ vs. RTN at 64 KiB & 16 KiB + 64 KiB FP32 oracle across all 3 seeds.

Runtime: ~22-30 min on Kaggle GPU T4 x2 (auto-parallel MVTec GPU 0 / VisA GPU 1)
         or ~35-45 min on GPU T4 x1, with atomic per-class resume checkpoints.

Outputs `/kaggle/working/tier5_gptq_optimality_dev27.zip`:
  - `per_class.csv` (all main + low-sample rows)
  - `summary.json` (macro means, 3-seed low-N stats, paired Wilcoxon/Holm/Bootstrap CI, parity checks)
  - `summary.md` (ready-to-paste Markdown + LaTeX tables)
  - `checkpoints/{dataset}/{category}.json` (atomic per-class resume)
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
from time import perf_counter
from typing import Any
import zipfile

import numpy as np
import torch

REPO_URLS = (
    "https://github.com/simble2k/lasq-ad.git",
)
REPO_DIR = Path("/tmp/lasq-ad")
DATA_TMP = Path("/tmp/sc203_dev27_data")
IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path("/content")
OUT_DIR = WORK_ROOT / "tier5_gptq_optimality_dev27"
OUT_ZIP = WORK_ROOT / "tier5_gptq_optimality_dev27.zip"

DEFAULT_HEADER_OVERHEAD_BYTES = 704  # ~670 B SC3B JSON header + 32 B safety margin
S2_GAMMA = 0.01
CD_MAX_PASSES = 10
GROUP_SIZE = 64
CLIP_ALPHAS = tuple(round(0.45 + 0.01 * i, 2) for i in range(56))  # 0.45 .. 1.00 (56-point grid)
LOW_N_LIST: tuple[int, ...] = (10, 20, 50)
LOW_N_SEEDS: tuple[int, ...] = (0, 1, 2)


# ==============================================================================
# Arm Specifications
# ==============================================================================
# Each main arm dict specifies:
#   arm, group, bits, solver, budget_kib, gamma, hessian_mode, offdiag_lambda, minor_strategy
def make_main_arms() -> list[dict[str, Any]]:
    def _a(
        arm: str,
        group: str,
        bits: int,
        solver: str,
        budget_kib: float,
        *,
        gamma: float = S2_GAMMA,
        hessian_mode: str = "full",
        offdiag_lambda: float = 1.0,
        minor_strategy: str = "contiguous",
    ) -> dict[str, Any]:
        return {
            "arm": arm,
            "group": group,
            "bits": bits,
            "solver": solver,
            "budget_kib": float(budget_kib),
            "gamma": float(gamma),
            "hessian_mode": hessian_mode,
            "offdiag_lambda": float(offdiag_lambda),
            "minor_strategy": minor_strategy,
        }

    return [
        # --- Group A: Stronger RTN vs. GPTQ (64 KiB 4-bit, 16 KiB 4-bit, 64 KiB 3-bit) ---
        _a("b4_gptq_64k",          "strong_rtn_64k4", 4, "gptq",          64.0),
        _a("b4_rtn_peak_64k",      "strong_rtn_64k4", 4, "rtn_peak",      64.0),
        _a("b4_rtn_mseclip_64k",   "strong_rtn_64k4", 4, "rtn_mseclip",   64.0),
        _a("b4_rtn_group64_64k",   "strong_rtn_64k4", 4, "rtn_group64",   64.0),

        _a("b4_gptq_16k",          "strong_rtn_16k4", 4, "gptq",          16.0),
        _a("b4_rtn_peak_16k",      "strong_rtn_16k4", 4, "rtn_peak",      16.0),
        _a("b4_rtn_mseclip_16k",   "strong_rtn_16k4", 4, "rtn_mseclip",   16.0),
        _a("b4_rtn_diaghclip_16k", "strong_rtn_16k4", 4, "rtn_diaghclip", 16.0),
        _a("b4_rtn_asym_16k",      "strong_rtn_16k4", 4, "rtn_asym",      16.0),
        _a("b4_rtn_group64_16k",   "strong_rtn_16k4", 4, "rtn_group64",   16.0),

        _a("b3_gptq_64k",          "strong_rtn_64k3", 3, "gptq",          64.0),
        _a("b3_rtn_peak_64k",      "strong_rtn_64k3", 3, "rtn_peak",      64.0),
        _a("b3_rtn_mseclip_64k",   "strong_rtn_64k3", 3, "rtn_mseclip",   64.0),
        _a("b3_rtn_diaghclip_64k", "strong_rtn_64k3", 3, "rtn_diaghclip", 64.0),
        _a("b3_rtn_asym_64k",      "strong_rtn_64k3", 3, "rtn_asym",      64.0),
        _a("b3_rtn_group64_64k",   "strong_rtn_64k3", 3, "rtn_group64",   64.0),

        # --- Group B: 1-Pass GPTQ vs. Multi-Pass Coordinate Descent (10 passes) ---
        _a("b4_gptq_cd10_16k",     "cd_16k4",         4, "gptq_cd10",     16.0),
        _a("b4_rtn_cd10_16k",      "cd_16k4",         4, "rtn_cd10",      16.0),
        _a("b3_gptq_cd10_64k",     "cd_64k3",         3, "gptq_cd10",     64.0),
        _a("b3_rtn_cd10_64k",      "cd_64k3",         3, "rtn_cd10",      64.0),
        _a("b2_gptq_64k",          "cd_64k2",         2, "gptq",          64.0),
        _a("b2_rtn_peak_64k",      "cd_64k2",         2, "rtn_peak",      64.0),
        _a("b2_gptq_cd10_64k",     "cd_64k2",         2, "gptq_cd10",     64.0),
        _a("b2_rtn_cd10_64k",      "cd_64k2",         2, "rtn_cd10",      64.0),

        # --- Group C: Projected Hessian (I - P_m) C_s (I - P_m) vs. Full C_s ---
        _a("b4_gptq_projh_64k",    "proj_hess",       4, "gptq",          64.0, hessian_mode="proj"),
        _a("b4_gptq_projh_16k",    "proj_hess",       4, "gptq",          16.0, hessian_mode="proj"),

        # --- Group D: 16 KiB gamma sensitivity, off-diag sweep, & Table 7 completion ---
        _a("b4_gptq_16k_g0",       "gamma_16k",       4, "gptq",          16.0, gamma=0.0),
        _a("b4_gptq_16k_g1e4",     "gamma_16k",       4, "gptq",          16.0, gamma=1e-4),
        _a("b4_gptq_16k_g1e3",     "gamma_16k",       4, "gptq",          16.0, gamma=1e-3),
        _a("b4_gptq_16k_g1e1",     "gamma_16k",       4, "gptq",          16.0, gamma=0.1),
        _a("b4_gptq_16k_g1",       "gamma_16k",       4, "gptq",          16.0, gamma=1.0),
        _a("b4_gptq_16k_off025",   "offdiag_16k",     4, "gptq",          16.0, hessian_mode="interp", offdiag_lambda=0.25),
        _a("b4_gptq_16k_off050",   "offdiag_16k",     4, "gptq",          16.0, hessian_mode="interp", offdiag_lambda=0.50),
        _a("b4_gptq_16k_off075",   "offdiag_16k",     4, "gptq",          16.0, hessian_mode="interp", offdiag_lambda=0.75),
        _a("b3_gptq_16k",          "bits_16k_full",   3, "gptq",          16.0),
        _a("b3_rtn_peak_16k",      "bits_16k_full",   3, "rtn_peak",      16.0),
        _a("b2_gptq_16k",          "bits_16k_full",   2, "gptq",          16.0),
        _a("b2_rtn_peak_16k",      "bits_16k_full",   2, "rtn_peak",      16.0),

        # --- Group E: Solving the "+0.8 pp above FP32 Oracle @ 16 KiB" mystery ---
        _a("oracle_fp32_contig_16k",  "oracle_mystery", 4, "fp32_oracle", 16.0, minor_strategy="contiguous"),
        _a("oracle_fp32_strided_16k", "oracle_mystery", 4, "fp32_oracle", 16.0, minor_strategy="strided"),
        _a("oracle_fp32_contig_64k",  "oracle_mystery", 4, "fp32_oracle", 64.0, minor_strategy="contiguous"),
    ]


MAIN_ARMS = make_main_arms()

EXPECTED_PARITY = {
    "b4_gptq_64k":     84.39,
    "b4_rtn_peak_64k": 83.72,
    "b4_gptq_16k":     78.28,
    "b3_gptq_64k":     84.41,
    "b2_gptq_64k":     83.88,
}

CSV_COLS = [
    "dataset", "cls", "arm", "group", "sample_n", "sample_seed",
    "bits", "solver", "budget_kib", "gamma", "hessian_mode", "offdiag_lambda", "minor_strategy",
    "kib", "aupro_05_pct", "aupro_30_pct", "pixel_ap_pct", "image_auroc_pct", "small_aupro_05_pct",
    "cols_392", "cols_784", "k_top_392", "k_top_784",
    "obj_h_gamma", "obj_h_raw", "build_energy_ratio",
    "delta_spec_norm", "sigma_min_uhat", "orthonorm_fro_err",
    "prop1_delta_lt_1", "prop1_bound_holds",
    "mass_kept_frac", "mass_dropped_comp_frac", "mass_principal_frac",
    "energy_kept_frac", "energy_dropped_comp_frac", "energy_principal_frac",
    "pixel_snr", "mean_clip_alpha", "cd_passes_used",
    "encode_ms", "load_ms", "n_train_used", "n_train_total", "n_test",
]


# ==============================================================================
# Exact DCT-II Matrix & Bit-Packed Byte Accounting
# ==============================================================================
def dct2_matrix_f64(d: int) -> torch.Tensor:
    a = torch.arange(d, dtype=torch.float64)[:, None]
    j = torch.arange(d, dtype=torch.float64)[None, :]
    t = torch.cos(math.pi * (2.0 * j + 1.0) * a / (2.0 * d))
    scale = torch.full((d, 1), math.sqrt(2.0 / d), dtype=torch.float64)
    scale[0, 0] = math.sqrt(1.0 / d)
    return scale * t


def bytes_per_col_solver(dim: int, bits: int, solver: str) -> int:
    """Exact serialized bytes per stored basis column including scale/offset overhead."""
    code_bytes = (dim * bits + 7) // 8
    if solver == "rtn_asym":
        return code_bytes + 4  # 1 FP16 scale + 1 FP16 zero/min offset
    if solver == "rtn_group64":
        n_groups = (dim + GROUP_SIZE - 1) // GROUP_SIZE
        return code_bytes + 2 * n_groups  # 1 FP16 scale per 64-entry group (12 * 2 = 24 B at D=768)
    # Standard per-column symmetric (1 FP16 scale)
    return code_bytes + 2


def allocate_equal_budget_cols(
    dims: list[int],
    max_cols_per_scale: list[int],
    bits: int,
    solver: str,
    budget_kib: float,
    header_bytes: int = DEFAULT_HEADER_OVERHEAD_BYTES,
) -> tuple[list[int], int]:
    """Exact byte-budget column allocation (equal across scales, capped at D - k_s)."""
    budget_bytes = int(round(budget_kib * 1024.0))
    means_bytes = sum(2 * d for d in dims)  # FP16 mean per scale
    fixed_bytes = int(header_bytes) + means_bytes
    avail = max(0, budget_bytes - fixed_bytes)
    n_scales = len(dims)
    bpc = [bytes_per_col_solver(d, bits, solver) for d in dims]

    cols = [0] * n_scales
    rem = avail
    active = list(range(n_scales))
    while active and rem > 0:
        share = rem // len(active)
        progressed = False
        next_active = []
        for s in active:
            add = min(max_cols_per_scale[s] - cols[s], share // bpc[s])
            if add > 0:
                cols[s] += add
                rem -= add * bpc[s]
                progressed = True
            if cols[s] < max_cols_per_scale[s] and rem >= bpc[s]:
                next_active.append(s)
        if not progressed:
            for s in active:
                if cols[s] < max_cols_per_scale[s] and rem >= bpc[s]:
                    cols[s] += 1
                    rem -= bpc[s]
                    progressed = True
            if not progressed:
                break
        active = next_active

    total_bytes = fixed_bytes + sum(c * b for c, b in zip(cols, bpc))
    assert total_bytes <= budget_bytes, f"Budget exceeded: {total_bytes} > {budget_bytes}"
    return cols, total_bytes


def pack_unsigned_nbits(u_codes: np.ndarray, bits: int) -> bytes:
    """Bit-pack unsigned codes in [0, 2^bits - 1] (shape (D, m)) column-major."""
    u = np.ascontiguousarray(u_codes.T, dtype=np.uint32)
    m, d = u.shape
    mask = (1 << bits) - 1
    if np.any(u > mask):
        raise ValueError(f"Code overflow for {bits}-bit packing")
    n_bytes_col = (d * bits + 7) // 8
    out = np.zeros((m, n_bytes_col), dtype=np.uint8)
    for col_idx in range(m):
        acc = 0
        nbits = 0
        byte_pos = 0
        for val in u[col_idx].tolist():
            acc |= (val & mask) << nbits
            nbits += bits
            while nbits >= 8:
                out[col_idx, byte_pos] = acc & 0xFF
                acc >>= 8
                nbits -= 8
                byte_pos += 1
        if nbits > 0:
            out[col_idx, byte_pos] = acc & 0xFF
    return out.tobytes()


def unpack_unsigned_nbits(buf: bytes, dim: int, m: int, bits: int) -> np.ndarray:
    """Unpack bit-packed codes back to shape (D, m) uint8."""
    n_bytes_col = (dim * bits + 7) // 8
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(m, n_bytes_col)
    mask = (1 << bits) - 1
    out = np.empty((m, dim), dtype=np.uint8)
    for col_idx in range(m):
        acc = 0
        nbits = 0
        j = 0
        for bval in raw[col_idx].tolist():
            acc |= bval << nbits
            nbits += 8
            while nbits >= bits and j < dim:
                out[col_idx, j] = acc & mask
                acc >>= bits
                nbits -= bits
                j += 1
    return out.T.copy()


# ==============================================================================
# Hessian Construction, Cholesky Factor, & Quantization Solvers
# ==============================================================================
def build_rotated_hessian_f64(
    cov_f64: torch.Tensor,
    dct_f64: torch.Tensor,
    *,
    u_true_f64: torch.Tensor | None = None,
    gamma: float = S2_GAMMA,
    hessian_mode: str = "full",
    offdiag_lambda: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact rotated raw Hessian H = T C T^T and damped solver Hessian H_gamma."""
    d = int(cov_f64.shape[0])
    c_d = 0.5 * (cov_f64.detach().cpu().double() + cov_f64.detach().cpu().double().T)
    h_raw = dct_f64 @ c_d @ dct_f64.T
    h_raw = 0.5 * (h_raw + h_raw.T)

    tr_mean = float(torch.trace(c_d).item()) / float(max(d, 1))
    damp = max(float(gamma) * tr_mean, 1e-12) if gamma > 0.0 else 1e-12

    if hessian_mode == "proj":
        # Exact Proposition 1 middle-numerator covariance: (I - P_m) C_s (I - P_m)
        if u_true_f64 is None:
            raise ValueError("hessian_mode='proj' requires u_true_f64")
        p_m = u_true_f64 @ u_true_f64.T
        i_minus_p = torch.eye(d, dtype=torch.float64) - p_m
        c_proj = i_minus_p @ c_d @ i_minus_p
        c_proj = 0.5 * (c_proj + c_proj.T)
        h_g = dct_f64 @ c_proj @ dct_f64.T
        h_g = 0.5 * (h_g + h_g.T)
        h_g.diagonal().add_(damp)
        return h_raw, h_g

    h_g = h_raw.clone()
    h_g.diagonal().add_(damp)

    if hessian_mode == "full":
        return h_raw, h_g
    if hessian_mode == "diag":
        return h_raw, torch.diag(torch.diagonal(h_g).clamp_min(1e-12))
    if hessian_mode == "interp":
        h_diag = torch.diag(torch.diagonal(h_g).clamp_min(1e-12))
        return h_raw, h_diag + float(offdiag_lambda) * (h_g - h_diag)
    raise ValueError(f"Unsupported hessian_mode: {hessian_mode}")


def _cholesky_upper_inv_f64(h_p: torch.Tensor) -> torch.Tensor:
    """Compute exact upper-triangular R (float64) such that R^T R = H_p^{-1}."""
    d = int(h_p.shape[0])
    eye = torch.eye(d, dtype=torch.float64)
    h_sym = 0.5 * (h_p + h_p.T)
    jitter = 0.0
    for attempt in range(8):
        try:
            cand = h_sym if jitter == 0.0 else (h_sym + jitter * eye)
            l_chol = torch.linalg.cholesky(cand)
            h_inv = torch.cholesky_inverse(l_chol)
            h_inv = 0.5 * (h_inv + h_inv.T)
            return torch.linalg.cholesky(h_inv, upper=True)
        except RuntimeError:
            tr_scale = float(torch.trace(h_sym).item()) / float(max(d, 1))
            jitter = max(tr_scale * (1e-6 * (10.0 ** attempt)), 1e-10)
    raise RuntimeError("Failed float64 Cholesky factorization for GPTQ")


def _make_sym_quantizer(bits: int, s_eff: torch.Tensor):
    """Return vectorized row/matrix symmetric quantizer fn: x -> (w_q, u_codes_uint8)."""
    if bits == 4:
        def _q(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q_s = torch.clamp(torch.round(x / s_eff), -7.0, 7.0)
            return q_s * s_eff, (q_s + 8.0).to(torch.uint8)
        return _q
    if bits == 3:
        def _q(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q_s = torch.clamp(torch.round(x / s_eff), -3.0, 3.0)
            return q_s * s_eff, (q_s + 4.0).to(torch.uint8)
        return _q
    if bits == 2:
        # 4-level mid-riser symmetric: {-1.5, -0.5, +0.5, +1.5} * s_eff
        def _q(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            u_c = torch.clamp(torch.round(x / s_eff + 1.5), 0.0, 3.0)
            return (u_c - 1.5) * s_eff, u_c.to(torch.uint8)
        return _q
    raise ValueError(f"Unsupported bits={bits}")


def _peak_scales_fp16(w: torch.Tensor, bits: int) -> torch.Tensor:
    max_abs = w.abs().amax(dim=0)
    if bits == 4:
        raw = max_abs / 7.0
    elif bits == 3:
        raw = max_abs / 3.0
    elif bits == 2:
        raw = max_abs * (2.0 / 3.0)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return raw.clamp_min(1e-7).to(torch.float16)


def _choose_mse_clipped_scales_fp16(
    w: torch.Tensor,
    bits: int,
    *,
    row_weights: torch.Tensor | None = None,
    alphas: tuple[float, ...] = CLIP_ALPHAS,
) -> tuple[torch.Tensor, float]:
    """Fine-grid per-column MSE-optimal (or diag(H)-weighted MSE-optimal) FP16 scale search."""
    d, m = int(w.shape[0]), int(w.shape[1])
    max_abs = w.abs().amax(dim=0)
    w_row = (
        torch.ones((d, 1), dtype=torch.float64)
        if row_weights is None
        else row_weights.reshape(d, 1).to(dtype=torch.float64).clamp_min(0.0)
    )
    best_err = torch.full((m,), float("inf"), dtype=torch.float64)
    best_scales = _peak_scales_fp16(w, bits)
    best_alpha = torch.ones((m,), dtype=torch.float64)

    for alpha in sorted(alphas, reverse=True):
        if bits == 4:
            sc_16 = ((alpha * max_abs) / 7.0).clamp_min(1e-7).to(torch.float16)
        elif bits == 3:
            sc_16 = ((alpha * max_abs) / 3.0).clamp_min(1e-7).to(torch.float16)
        elif bits == 2:
            sc_16 = ((alpha * max_abs) * (2.0 / 3.0)).clamp_min(1e-7).to(torch.float16)
        else:
            raise ValueError(f"Unsupported bits={bits}")
        s_eff = sc_16.float().double()
        q_fn = _make_sym_quantizer(bits, s_eff[None, :])
        w_q, _ = q_fn(w)
        err = (w_row * (w - w_q).square()).sum(dim=0)
        better = err < best_err
        if better.any():
            best_err = torch.where(better, err, best_err)
            best_scales = torch.where(better, sc_16, best_scales)
            best_alpha = torch.where(better, torch.full_like(best_alpha, float(alpha)), best_alpha)

    return best_scales, float(best_alpha.mean().item())


def _run_coordinate_descent_f64(
    w: torch.Tensor,
    w_hat_init: torch.Tensor,
    u_codes_init: torch.Tensor,
    h_g: torch.Tensor,
    s_eff: torch.Tensor,
    bits: int,
    perm: torch.Tensor,
    *,
    max_passes: int = CD_MAX_PASSES,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Exact vectorized Coordinate Descent minimizing tr((W_hat - W)^T H_gamma (W_hat - W)).

    Maintains G = H_gamma @ (W_hat - W). For row i across all m columns simultaneously:
        delta_i^* = -G[i] / H_gamma[i, i]
        W_hat_new[i] = Quant_b(W_hat[i] - G[i] / H_gamma[i, i])
        G += H_gamma[:, i:i+1] * (W_hat_new[i] - W_hat[i])[None, :]
    Strictly monotonic: f(Delta_new) <= f(Delta_old) at every step.
    """
    q_row_fn = _make_sym_quantizer(bits, s_eff)
    w_hat = w_hat_init.clone()
    u_codes = u_codes_init.clone()
    diag_h = torch.diagonal(h_g).clamp_min(1e-12)
    g_mat = h_g @ (w_hat - w)  # (D, m)
    perm_list = perm.tolist()

    passes_used = 0
    for p in range(1, max_passes + 1):
        changed = False
        for i in perm_list:
            cand_cont = w_hat[i] - g_mat[i] / diag_h[i]
            w_q_new, u_c_new = q_row_fn(cand_cont)
            step = w_q_new - w_hat[i]
            if torch.any(step != 0.0):
                changed = True
                w_hat[i] = w_q_new
                u_codes[i] = u_c_new
                g_mat.add_(h_g[:, i : i + 1] * step[None, :])
        passes_used = p
        if not changed:
            break
        # Re-sync residual matrix once per sweep to prevent float64 accumulation drift
        g_mat = h_g @ (w_hat - w)
    return w_hat, u_codes, passes_used


def quantize_columns_tier5(
    u_true: torch.Tensor,
    cov_f64: torch.Tensor,
    dct_f64: torch.Tensor,
    *,
    bits: int,
    solver: str,
    gamma: float = S2_GAMMA,
    hessian_mode: str = "full",
    offdiag_lambda: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Quantize U_m (D, m) in DCT-rotated space W = T_D U_m using any Tier 5 solver.

    Returns (u_hat_f64, diagnostics_dict) where diagnostics includes exact objective values,
    encode_ms, clipping alpha, CD passes, and verified bit-pack round-trip.
    """
    d, m = int(u_true.shape[0]), int(u_true.shape[1])
    u_d = u_true.detach().cpu().double()
    w = dct_f64 @ u_d  # (D, m)
    h_raw, h_g = build_rotated_hessian_f64(
        cov_f64, dct_f64, u_true_f64=u_d,
        gamma=gamma, hessian_mode=hessian_mode, offdiag_lambda=offdiag_lambda,
    )

    t0 = perf_counter()
    mean_alpha = 1.0
    cd_passes = 0

    if solver == "rtn_asym":
        q_levels = float((1 << bits) - 1)
        w_min_16 = w.amin(dim=0).to(torch.float16)
        w_max = w.amax(dim=0)
        z_eff = w_min_16.float().double()
        s_16 = ((w_max - z_eff).clamp_min(1e-7) / q_levels).clamp_min(1e-7).to(torch.float16)
        s_eff = s_16.float().double()
        u_codes = torch.clamp(torch.round((w - z_eff[None, :]) / s_eff[None, :]), 0.0, q_levels).to(torch.uint8)
        w_hat = z_eff[None, :] + u_codes.double() * s_eff[None, :]

    elif solver == "rtn_group64":
        w_hat = torch.empty_like(w)
        u_codes = torch.empty((d, m), dtype=torch.uint8)
        for g0 in range(0, d, GROUP_SIZE):
            g1 = min(d, g0 + GROUP_SIZE)
            wg = w[g0:g1]
            sc_g = _peak_scales_fp16(wg, bits)
            s_eff_g = sc_g.float().double()
            q_fn = _make_sym_quantizer(bits, s_eff_g[None, :])
            w_hat[g0:g1], u_codes[g0:g1] = q_fn(wg)

    elif solver in ("rtn_peak", "rtn_mseclip", "rtn_diaghclip", "rtn_cd10"):
        if solver == "rtn_mseclip":
            scales_16, mean_alpha = _choose_mse_clipped_scales_fp16(w, bits, row_weights=None)
        elif solver == "rtn_diaghclip":
            scales_16, mean_alpha = _choose_mse_clipped_scales_fp16(w, bits, row_weights=torch.diagonal(h_g))
        else:
            scales_16 = _peak_scales_fp16(w, bits)
        s_eff = scales_16.float().double()
        q_fn = _make_sym_quantizer(bits, s_eff[None, :])
        w_hat, u_codes = q_fn(w)

        if solver == "rtn_cd10":
            diag_h = torch.diagonal(h_g).tolist()
            perm = torch.tensor(sorted(range(d), key=lambda i: (-float(diag_h[i]), i)), dtype=torch.long)
            w_hat, u_codes, cd_passes = _run_coordinate_descent_f64(
                w, w_hat, u_codes, h_g, s_eff, bits, perm, max_passes=CD_MAX_PASSES
            )

    elif solver in ("gptq", "gptq_cd10"):
        scales_16 = _peak_scales_fp16(w, bits)
        s_eff = scales_16.float().double()
        q_row_fn = _make_sym_quantizer(bits, s_eff)

        diag_h = torch.diagonal(h_g).tolist()
        perm = torch.tensor(sorted(range(d), key=lambda i: (-float(diag_h[i]), i)), dtype=torch.long)
        inv_perm = torch.argsort(perm)
        h_p = h_g[perm][:, perm]
        r_up = _cholesky_upper_inv_f64(h_p)

        w_work = w[perm].clone()
        w_hat_p = torch.empty_like(w_work)
        u_codes_p = torch.empty((d, m), dtype=torch.uint8)
        for i in range(d):
            w_q, u_c = q_row_fn(w_work[i])
            w_hat_p[i] = w_q
            u_codes_p[i] = u_c
            err = w_work[i] - w_q
            if i + 1 < d:
                coeff = r_up[i, i + 1 :] / r_up[i, i]
                w_work[i + 1 :] -= coeff[:, None] * err[None, :]
        w_hat = w_hat_p[inv_perm]
        u_codes = u_codes_p[inv_perm]

        if solver == "gptq_cd10":
            w_hat, u_codes, cd_passes = _run_coordinate_descent_f64(
                w, w_hat, u_codes, h_g, s_eff, bits, perm, max_passes=CD_MAX_PASSES
            )
    else:
        raise ValueError(f"Unsupported solver: {solver}")

    encode_ms = (perf_counter() - t0) * 1000.0

    # Verify exact bit-pack round-trip
    u_np = u_codes.numpy()
    packed = pack_unsigned_nbits(u_np, bits)
    unpacked = unpack_unsigned_nbits(packed, d, m, bits)
    assert np.array_equal(unpacked, u_np), f"{bits}-bit pack/unpack mismatch for solver={solver}"

    delta = w_hat - w
    # Exact objective values under solver's damped Hessian H_gamma AND true raw covariance Hessian H
    obj_h_gamma = float(torch.sum(delta * (h_g @ delta)).item())
    obj_h_raw = float(torch.sum(delta * (h_raw @ delta)).item())
    delta_spec_norm = float(torch.linalg.matrix_norm(delta, ord=2).item())
    u_hat = dct_f64.T @ w_hat
    svals = torch.linalg.svdvals(u_hat)
    sigma_min = float(svals[-1].item()) if svals.numel() > 0 else 0.0

    return u_hat, {
        "obj_h_gamma": obj_h_gamma,
        "obj_h_raw": obj_h_raw,
        "delta_spec_norm": delta_spec_norm,
        "sigma_min_uhat": sigma_min,
        "prop1_delta_lt_1": float(delta_spec_norm < 1.0),
        "mean_clip_alpha": mean_alpha,
        "cd_passes_used": float(cd_passes),
        "encode_ms": encode_ms,
    }


def spectral_decomposition_3region(
    q_d: torch.Tensor,
    sp,
    kept_idx: torch.Tensor,
) -> dict[str, float]:
    r"""Decompose Q's subspace mass and normal energy across 3 disjoint eigenspace regions:
      1) Principal U_k                : indices [0, k_top)
      2) Dropped complement U_{perp\m}: indices in [k_top, D) \ kept_idx
      3) Kept complement U_m          : indices in kept_idx
    Mass fractions sum to 1.0; energy fractions sum to 1.0.
    """
    d, m = int(q_d.shape[0]), int(q_d.shape[1])
    if m == 0:
        return {
            "mass_kept_frac": 1.0, "mass_dropped_comp_frac": 0.0, "mass_principal_frac": 0.0,
            "energy_kept_frac": 1.0, "energy_dropped_comp_frac": 0.0, "energy_principal_frac": 0.0,
        }
    u_all = sp.evecs.detach().cpu().double()  # (D, D)
    evals = sp.evals.detach().cpu().double().clamp_min(0.0)  # (D,)
    proj_sq = (u_all.T @ q_d).square().sum(dim=1)  # (D,), sum = m
    e_contrib = proj_sq * evals  # (D,), sum = tr(Q^T C Q)

    k_top = int(sp.k_top)
    mask_princ = torch.zeros(d, dtype=torch.bool)
    mask_princ[:k_top] = True
    mask_kept = torch.zeros(d, dtype=torch.bool)
    mask_kept[kept_idx] = True
    mask_drop_comp = (~mask_princ) & (~mask_kept)

    tot_mass = max(float(proj_sq.sum().item()), 1e-12)
    tot_energy = max(float(e_contrib.sum().item()), 1e-12)
    return {
        "mass_kept_frac": float(proj_sq[mask_kept].sum().item()) / tot_mass,
        "mass_dropped_comp_frac": float(proj_sq[mask_drop_comp].sum().item()) / tot_mass,
        "mass_principal_frac": float(proj_sq[mask_princ].sum().item()) / tot_mass,
        "energy_kept_frac": float(e_contrib[mask_kept].sum().item()) / tot_energy,
        "energy_dropped_comp_frac": float(e_contrib[mask_drop_comp].sum().item()) / tot_energy,
        "energy_principal_frac": float(e_contrib[mask_princ].sum().item()) / tot_energy,
    }


def select_complement_indices(sp, m_s: int, minor_strategy: str) -> torch.Tensor:
    d = int(sp.dim)
    if minor_strategy == "contiguous":
        return torch.arange(d - m_s, d, dtype=torch.long)
    if minor_strategy == "strided":
        if m_s <= 1:
            return torch.tensor([d - 1], dtype=torch.long)
        return torch.linspace(int(sp.k_top), d - 1, m_s).round().long()
    raise ValueError(f"Unsupported minor_strategy: {minor_strategy}")


def build_loaded_bank_tier5(
    spectra: list,
    covs_f64: list[torch.Tensor],
    arm_cfg: dict[str, Any],
    device: torch.device,
    dct_cache: dict[int, torch.Tensor],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Encode & decode one Tier 5 bank, returning (loaded_bank, rich_diagnostics)."""
    bits = int(arm_cfg["bits"])
    solver = str(arm_cfg["solver"])
    budget_kib = float(arm_cfg["budget_kib"])
    gamma = float(arm_cfg["gamma"])
    hessian_mode = str(arm_cfg["hessian_mode"])
    offdiag_lambda = float(arm_cfg["offdiag_lambda"])
    minor_strategy = str(arm_cfg["minor_strategy"])

    dims = [int(sp.dim) for sp in spectra]
    max_cols = [max(1, int(sp.dim - sp.k_top)) for sp in spectra]
    alloc_solver = "gptq" if solver == "fp32_oracle" else solver
    cols_per_scale, total_bytes = allocate_equal_budget_cols(
        dims, max_cols, bits, alloc_solver, budget_kib, DEFAULT_HEADER_OVERHEAD_BYTES
    )

    heads = []
    encode_ms_tot = 0.0
    load_ms_tot = 0.0
    obj_hg_tot = 0.0
    obj_hr_tot = 0.0
    max_delta_norm = 0.0
    min_sigma = float("inf")
    max_ortho_err = 0.0
    ratios = []
    alphas = []
    cd_passes_list = []
    decomp_accum: dict[str, list[float]] = {
        "mass_kept_frac": [], "mass_dropped_comp_frac": [], "mass_principal_frac": [],
        "energy_kept_frac": [], "energy_dropped_comp_frac": [], "energy_principal_frac": [],
    }
    prop1_all_lt_1 = True
    prop1_all_holds = True

    for sp, cov_f64, m_s in zip(spectra, covs_f64, cols_per_scale):
        d = int(sp.dim)
        kept_idx = select_complement_indices(sp, m_s, minor_strategy)
        u_true = sp.evecs[:, kept_idx].detach().cpu().double()
        mu_f32 = sp.mu.detach().cpu().to(torch.float16).float().to(device)
        c_d = 0.5 * (cov_f64.detach().cpu().double() + cov_f64.detach().cpu().double().T)

        if solver == "fp32_oracle":
            t_ld = perf_counter()
            q_d = u_true
            load_ms_tot += (perf_counter() - t_ld) * 1000.0
            delta_norm = 0.0
            sig_min = 1.0
            delta_lt_1 = True
            bound_ok = True
            exact_e = float(torch.trace(u_true.T @ c_d @ u_true).item())
            post_e = float(torch.trace(q_d.T @ c_d @ q_d).item())
            ratio = post_e / max(exact_e, 1e-12)
            ortho_err = float(torch.linalg.matrix_norm(q_d.T @ q_d - torch.eye(m_s, dtype=torch.float64), ord="fro").item())
            alphas.append(1.0)
            cd_passes_list.append(0.0)
        else:
            if d not in dct_cache:
                dct_cache[d] = dct2_matrix_f64(d)
            dct_f64 = dct_cache[d]
            u_hat, qdiag = quantize_columns_tier5(
                u_true, c_d, dct_f64,
                bits=bits, solver=solver, gamma=gamma,
                hessian_mode=hessian_mode, offdiag_lambda=offdiag_lambda,
            )
            encode_ms_tot += qdiag["encode_ms"]
            obj_hg_tot += qdiag["obj_h_gamma"]
            obj_hr_tot += qdiag["obj_h_raw"]
            delta_norm = qdiag["delta_spec_norm"]
            sig_min = qdiag["sigma_min_uhat"]
            delta_lt_1 = bool(delta_norm < 1.0)
            alphas.append(qdiag["mean_clip_alpha"])
            cd_passes_list.append(qdiag["cd_passes_used"])

            t_ld = perf_counter()
            q_d, _ = torch.linalg.qr(u_hat, mode="reduced")
            load_ms_tot += (perf_counter() - t_ld) * 1000.0
            ortho_err = float(torch.linalg.matrix_norm(q_d.T @ q_d - torch.eye(m_s, dtype=torch.float64), ord="fro").item())
            exact_e = float(torch.trace(u_true.T @ c_d @ u_true).item())
            post_e = float(torch.trace(q_d.T @ c_d @ q_d).item())
            ratio = post_e / max(exact_e, 1e-12)
            err_u = u_hat - u_true
            num_bound = float(torch.trace(err_u.T @ c_d @ err_u).item())
            rhs = num_bound / max(sig_min * sig_min, 1e-12)
            bound_ok = (post_e - exact_e) <= (rhs + 1e-6 * max(1.0, abs(rhs)))

        dec = spectral_decomposition_3region(q_d, sp, kept_idx)
        for k, v in dec.items():
            decomp_accum[k].append(v)

        max_delta_norm = max(max_delta_norm, delta_norm)
        min_sigma = min(min_sigma, sig_min)
        max_ortho_err = max(max_ortho_err, ortho_err)
        ratios.append(ratio)
        prop1_all_lt_1 = prop1_all_lt_1 and delta_lt_1
        prop1_all_holds = prop1_all_holds and bound_ok

        heads.append({
            "mu": mu_f32,
            "Q": q_d.float().to(device).contiguous(),
            "side": "minor",
            "dim": d,
            "m": m_s,
            "codec": f"int{bits}" if solver != "fp32_oracle" else "fp32",
        })

    if solver == "fp32_oracle":
        reported_bytes = sum(2 * d + 4 * d * m_s for d, m_s in zip(dims, cols_per_scale))
    else:
        reported_bytes = total_bytes

    loaded = {"header": {"sw": [0.4, 0.6], "version": "tier5"}, "heads": heads, "load_ms": load_ms_tot}
    meta = {
        "raw_bytes": reported_bytes,
        "cols_per_scale": cols_per_scale,
        "k_top_per_scale": [int(sp.k_top) for sp in spectra],
        "obj_h_gamma": round(obj_hg_tot, 6),
        "obj_h_raw": round(obj_hr_tot, 6),
        "delta_spec_norm": round(max_delta_norm, 5),
        "sigma_min_uhat": round(min_sigma, 5),
        "orthonorm_fro_err": round(max_ortho_err, 6),
        "build_energy_ratio": round(float(np.mean(ratios)), 4),
        "prop1_delta_lt_1": int(prop1_all_lt_1),
        "prop1_bound_holds": int(prop1_all_holds),
        "mean_clip_alpha": round(float(np.mean(alphas)), 4),
        "cd_passes_used": round(float(np.mean(cd_passes_list)), 2),
        "encode_ms": round(encode_ms_tot, 3),
        "load_ms": round(load_ms_tot, 3),
        **{k: round(float(np.mean(v)), 6) for k, v in decomp_accum.items()},
    }
    return loaded, meta


def compute_pixel_snr(maps: torch.Tensor, masks: np.ndarray) -> float:
    """Mean anomaly score on defective pixels divided by mean anomaly score on normal pixels."""
    m_np = maps.detach().cpu().numpy().astype(np.float64)
    gt = np.asarray(masks, dtype=bool)
    pos = m_np[gt]
    neg = m_np[~gt]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    return float(pos.mean() / max(neg.mean(), 1e-12))


# ==============================================================================
# Single-Pass Feature Extraction + Low-Sample (N=10, 20, 50 x 3 seeds) Streaming
# ==============================================================================
@torch.no_grad()
def extract_single_pass_with_lown(
    train_paths: list[Path],
    test_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
    ev_threshold: float = 0.99,
) -> dict[str, Any]:
    """Exact bit-identical mid_5_8 extraction (matching run_ablation_100pct.py) while
    simultaneously accumulating OnlineCovAccumulator for N in {10, 20, 50} x seeds {0, 1, 2}
    during the SAME single streaming pass (ZERO extra DINOv2 forward passes!).
    """
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches
    from experiments.streaming_pca import OnlineCovAccumulator

    all_indices = list(BLOCKS)
    n_train = len(train_paths)

    # Pre-select deterministic image indices for each (N, seed)
    subset_indices: dict[tuple[int, int], set[int]] = {}
    lown_accs: dict[tuple[int, int], list[OnlineCovAccumulator | None]] = {}
    for seed in LOW_N_SEEDS:
        rng = np.random.default_rng(20260 + int(seed))
        perm = rng.permutation(n_train)
        for n_sub in LOW_N_LIST:
            k = min(int(n_sub), n_train)
            key = (int(n_sub), int(seed))
            subset_indices[key] = set(int(x) for x in perm[:k].tolist())
            lown_accs[key] = [None, None]

    full_accs: list[OnlineCovAccumulator | None] = [None, None]
    img_offset = 0

    for b392, b784 in _iter_batches(train_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        cur_bs = int(b392.shape[0])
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
        tok392 = (sum(t.float() for t in lv392) / float(len(lv392))).half()
        tok784 = (sum(t.float() for t in lv784) / float(len(lv784))).half()

        for s_idx, tok in enumerate((tok392, tok784)):
            dim = int(tok.shape[-1])
            if full_accs[s_idx] is None:
                full_accs[s_idx] = OnlineCovAccumulator(dim, device=device)
            full_accs[s_idx].update(tok)

            for key, id_set in subset_indices.items():
                sel = [b_i for b_i in range(cur_bs) if (img_offset + b_i) in id_set]
                if sel:
                    if lown_accs[key][s_idx] is None:
                        lown_accs[key][s_idx] = OnlineCovAccumulator(dim, device=device)
                    lown_accs[key][s_idx].update(tok[sel])

        img_offset += cur_bs

    full_sps, full_covs = [], []
    for acc in full_accs:
        assert acc is not None
        sp, cov = acc.finalize(ev_threshold=ev_threshold)
        full_sps.append(sp)
        full_covs.append(cov)

    lown_stats: dict[tuple[int, int], tuple[list, list[torch.Tensor], int]] = {}
    for key, acc_pair in lown_accs.items():
        sps_k, covs_k = [], []
        for acc in acc_pair:
            assert acc is not None
            sp, cov = acc.finalize(ev_threshold=ev_threshold)
            sps_k.append(sp)
            covs_k.append(cov)
        lown_stats[key] = (sps_k, covs_k, len(subset_indices[key]))

    # 2) Single test pass (exact match to run_ablation_100pct.py)
    t392_chunks, t784_chunks = [], []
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
        t392_chunks.append((sum(t.float() for t in lv392) / float(len(lv392))).half().cpu())
        t784_chunks.append((sum(t.float() for t in lv784) / float(len(lv784))).half().cpu())

    return {
        "full_spectra": full_sps,
        "full_covs": full_covs,
        "lown_stats": lown_stats,
        "test_tokens": [torch.cat(t392_chunks, dim=0), torch.cat(t784_chunks, dim=0)],
    }


# ==============================================================================
# Paired Statistical Tests (Bootstrap 95% CI + Wilcoxon + Holm, +/- 0.5 pp)
# ==============================================================================
def paired_stats_family(
    diffs_by_name: dict[str, np.ndarray],
    *,
    margin_pp: float = 0.5,
    n_boot: int = 10_000,
    seed: int = 203,
) -> dict[str, dict[str, Any]]:
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    raw_p: dict[str, float] = {}
    out: dict[str, dict[str, Any]] = {}

    for name, diff in diffs_by_name.items():
        d = np.asarray(diff, dtype=np.float64)
        n = len(d)
        mean_d = float(np.mean(d))
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = d[idx].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        if np.allclose(d, 0.0):
            p_val = 1.0
        else:
            p_val = float(wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)
        raw_p[name] = p_val
        out[name] = {
            "delta_pp": round(mean_d, 4),
            "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "won": int(np.sum(d > 0.0)),
            "total": int(n),
            "p_raw": p_val,
        }

    m_tests = len(raw_p)
    order = sorted(raw_p.keys(), key=lambda k: raw_p[k])
    running_max = 0.0
    for rank, k in enumerate(order):
        p_adj = min(1.0, raw_p[k] * (m_tests - rank))
        running_max = max(running_max, p_adj)
        out[k]["p_holm"] = round(running_max, 6)
        lo, hi = out[k]["ci95"]
        if lo >= -margin_pp and hi <= margin_pp:
            verdict = "equivalent"
        elif running_max < 0.05 and (lo > 0.0 or hi < 0.0):
            verdict = "win" if out[k]["delta_pp"] > 0 else "loss"
        else:
            verdict = "inconclusive"
        out[k]["verdict"] = verdict
    return out


# ==============================================================================
# Repo & Dataset Setup
# ==============================================================================
def ensure_deps_and_repo(repo_dir_override: Path | None = None, *, install_deps: bool = True) -> Path:
    local_checkout = Path(__file__).resolve().parents[1]
    if repo_dir_override is not None:
        repo_dir = repo_dir_override
    elif (local_checkout / "lasq_ad" / "features.py").is_file():
        repo_dir = local_checkout
    else:
        repo_dir = REPO_DIR
    if install_deps and repo_dir_override is None and repo_dir == REPO_DIR:
        for pkg in ("timm", "huggingface_hub", "scipy"):
            try:
                __import__(pkg)
            except ImportError:
                print(f"Installing {pkg} ...", flush=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

    if not (repo_dir / "lasq_ad" / "features.py").is_file():
        if repo_dir_override is not None and repo_dir.exists():
            raise FileNotFoundError(f"No lasq_ad/ package in --repo-dir {repo_dir}: update that checkout or drop the option")
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        last_err = None
        for url in REPO_URLS:
            try:
                print(f"Cloning {url} -> {repo_dir} ...", flush=True)
                subprocess.run(["git", "clone", "--depth", "1", url, str(repo_dir)], check=True)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"Could not clone repo from {REPO_URLS}: {last_err}")

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    return repo_dir


def download_file(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 1024 * 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} ...", flush=True)
    subprocess.run(["curl", "-fL", "-C", "-", "--progress-bar", "-o", str(dst), url], check=True)
    return dst


def ensure_datasets(find_mvtec_root, find_visa_root, datasets: list[str]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    search_roots = [INPUT_ROOT, DATA_TMP, Path("./datasets"), Path.cwd(), Path.cwd().parent]

    if "mvtec_ad" in datasets:
        root = find_mvtec_root(search_roots)
        if root is None:
            mv_dir = DATA_TMP / "mvtec_ad"
            mv_dir.mkdir(parents=True, exist_ok=True)
            tar_path = DATA_TMP / "mvtec_anomaly_detection.tar.xz"
            try:
                download_file(
                    "https://www.mydrive.ch/shares/163178/c8212c2166a9e4dfe22dd1bed476a345/download/420938113-1629960298/mvtec_anomaly_detection.tar.xz",
                    tar_path,
                )
            except Exception as exc:
                print(f"[MVTec AD] Primary URL failed ({exc}), trying HuggingFace ...", flush=True)
                from huggingface_hub import hf_hub_download
                tar_path = Path(hf_hub_download(
                    repo_id="ProgrammerGnome/MVTecAD",
                    filename="mvtec_anomaly_detection.tar.xz",
                    repo_type="dataset",
                    local_dir=str(DATA_TMP / "_hf_mvtec"),
                ))
            print("[MVTec AD] Extracting ...", flush=True)
            with tarfile.open(tar_path, "r:xz") as tf:
                tf.extractall(mv_dir)
            tar_path.unlink(missing_ok=True)
            root = find_mvtec_root([mv_dir])
            if root is None:
                raise RuntimeError("MVTec AD extracted but root could not be located.")
        roots["mvtec_ad"] = root

    if "visa" in datasets:
        root = find_visa_root(search_roots)
        if root is None:
            vs_dir = DATA_TMP / "visa"
            vs_dir.mkdir(parents=True, exist_ok=True)
            tar_path = download_file(
                "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
                DATA_TMP / "VisA_20220922.tar",
            )
            print("[VisA] Extracting ...", flush=True)
            with tarfile.open(tar_path, "r:*") as tf:
                tf.extractall(vs_dir)
            tar_path.unlink(missing_ok=True)
            root = find_visa_root([vs_dir])
            if root is None:
                raise RuntimeError("VisA extracted but root could not be located.")
        roots["visa"] = root

    return roots


def prewarm_dinov2(load_dinov2_encoder) -> None:
    print("Pre-warming DINOv2-B/14-reg4 weights on CPU ...", flush=True)
    enc = load_dinov2_encoder(arch="b14", device=torch.device("cpu"), max_block=8)
    del enc
    gc.collect()


# ==============================================================================
# Worker Loop (Dev-27 100%-train 256x256 Exact Protocol)
# ==============================================================================
def run_worker(
    datasets: list[str],
    gpu_id: int,
    *,
    smoke_test: bool,
    batch_size: int,
    workers: int,
    no_resume: bool,
) -> list[dict]:
    from lasq_ad.features import load_dinov2_encoder
    from lasq_ad.metrics import ExtendedLocalization
    from lasq_ad.scoring import score_multiscale_bank
    from experiments.datasets.mvtec_visa import (
        EXPECTED_OFFICIAL_TRAIN_TOTALS,
        MVTEC_CATEGORIES,
        VISA_CATEGORIES,
        count_train_images,
        find_mvtec_root,
        find_visa_root,
        load_mvtec_category,
        load_visa_category,
    )
    from experiments.run_ablation_100pct import _eval_scores_and_maps

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available() and gpu_id >= 0:
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    tag_prefix = f"[{'+'.join(datasets)} | {device}]"
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"{tag_prefix} Device: {device} | GPU: {gpu_name}", flush=True)

    roots = ensure_datasets(find_mvtec_root, find_visa_root, datasets)
    if not smoke_test:
        for ds in datasets:
            tot = sum(count_train_images(ds, roots[ds]).values())
            exp = EXPECTED_OFFICIAL_TRAIN_TOTALS[ds]
            if tot != exp:
                raise RuntimeError(f"Train count mismatch for {ds}: {tot} != {exp}")

    encoder = load_dinov2_encoder(arch="b14", device=device, max_block=8)
    dct_cache: dict[int, torch.Tensor] = {}
    collected_rows: list[dict] = []

    def _eval_one_arm(
        spectra: list,
        covs_f64: list[torch.Tensor],
        test_tokens: list[torch.Tensor],
        arm_cfg: dict[str, Any],
        split,
        evaluator,
        *,
        sample_n: int,
        sample_seed: int,
    ) -> dict[str, Any]:
        loaded, meta = build_loaded_bank_tier5(spectra, covs_f64, arm_cfg, device, dct_cache)
        img_scores, maps = score_multiscale_bank(test_tokens, loaded, device, out_size=(256, 256))
        snr = compute_pixel_snr(maps, split.masks)
        c0, c1 = meta["cols_per_scale"][0], meta["cols_per_scale"][1]
        eval_row = _eval_scores_and_maps(
            arm_cfg["arm"],
            split.dataset,
            split.category,
            img_scores,
            maps,
            meta["raw_bytes"],
            0,
            meta["load_ms"],
            hashlib.sha256(f"{split.dataset}:{split.category}:{arm_cfg['arm']}".encode()).hexdigest()[:16],
            c0,
            c1,
            "minor+minor",
            0.0,
            meta["orthonorm_fro_err"],
            meta["build_energy_ratio"],
            bool(meta["prop1_bound_holds"]),
            split,
            evaluator,
            device,
            out_size=(256, 256),
        )
        return {
            "dataset": split.dataset,
            "cls": split.category,
            "arm": arm_cfg["arm"],
            "group": arm_cfg["group"],
            "sample_n": sample_n,
            "sample_seed": sample_seed,
            "bits": arm_cfg["bits"],
            "solver": arm_cfg["solver"],
            "budget_kib": arm_cfg["budget_kib"],
            "gamma": arm_cfg["gamma"],
            "hessian_mode": arm_cfg["hessian_mode"],
            "offdiag_lambda": arm_cfg["offdiag_lambda"],
            "minor_strategy": arm_cfg["minor_strategy"],
            "kib": round(meta["raw_bytes"] / 1024.0, 2),
            "aupro_05_pct": eval_row["aupro_05_pct"],
            "aupro_30_pct": eval_row["aupro_30_pct"],
            "pixel_ap_pct": eval_row["pixel_ap_pct"],
            "image_auroc_pct": eval_row["image_auroc_pct"],
            "small_aupro_05_pct": eval_row["small_aupro_05_pct"],
            "cols_392": c0,
            "cols_784": c1,
            "k_top_392": meta["k_top_per_scale"][0],
            "k_top_784": meta["k_top_per_scale"][1],
            "obj_h_gamma": meta["obj_h_gamma"],
            "obj_h_raw": meta["obj_h_raw"],
            "build_energy_ratio": meta["build_energy_ratio"],
            "delta_spec_norm": meta["delta_spec_norm"],
            "sigma_min_uhat": meta["sigma_min_uhat"],
            "orthonorm_fro_err": meta["orthonorm_fro_err"],
            "prop1_delta_lt_1": meta["prop1_delta_lt_1"],
            "prop1_bound_holds": meta["prop1_bound_holds"],
            "mass_kept_frac": meta["mass_kept_frac"],
            "mass_dropped_comp_frac": meta["mass_dropped_comp_frac"],
            "mass_principal_frac": meta["mass_principal_frac"],
            "energy_kept_frac": meta["energy_kept_frac"],
            "energy_dropped_comp_frac": meta["energy_dropped_comp_frac"],
            "energy_principal_frac": meta["energy_principal_frac"],
            "pixel_snr": round(snr, 4),
            "mean_clip_alpha": meta["mean_clip_alpha"],
            "cd_passes_used": meta["cd_passes_used"],
            "encode_ms": meta["encode_ms"],
            "load_ms": meta["load_ms"],
            "n_train_used": sample_n,
            "n_train_total": len(split.train_paths),
            "n_test": len(split.test_paths),
        }

    for ds in datasets:
        cats = (["leather"] if ds == "mvtec_ad" else ["cashew"]) if smoke_test else list(
            MVTEC_CATEGORIES if ds == "mvtec_ad" else VISA_CATEGORIES
        )
        loader = load_mvtec_category if ds == "mvtec_ad" else load_visa_category

        for idx, cat in enumerate(cats, 1):
            ckpt = OUT_DIR / "checkpoints" / ds / f"{cat}.json"
            if ckpt.is_file() and not no_resume:
                saved = json.loads(ckpt.read_text(encoding="utf-8"))
                collected_rows.extend(saved["rows"])
                print(f"{tag_prefix} [{ds} {idx}/{len(cats)}] {cat}: resumed ({len(saved['rows'])} rows)", flush=True)
                continue

            t0 = perf_counter()
            split = loader(roots[ds], cat, mask_size=(256, 256))
            n_tr = len(split.train_paths)
            print(
                f"{tag_prefix} [{ds} {idx}/{len(cats)}] {cat}: train={n_tr}, test={len(split.test_paths)} ...",
                flush=True,
            )
            extracted = extract_single_pass_with_lown(
                split.train_paths,
                split.test_paths,
                encoder,
                device,
                batch_size=batch_size,
                workers=workers,
                ev_threshold=0.99,
            )
            full_sps = extracted["full_spectra"]
            full_covs = extracted["full_covs"]
            lown_stats = extracted["lown_stats"]
            test_tokens = extracted["test_tokens"]
            evaluator = ExtendedLocalization(split.masks).on_device(device)

            cat_rows: list[dict] = []

            # 1) Main full-train Dev-27 arms (Groups A-E)
            for arm_cfg in MAIN_ARMS:
                cat_rows.append(
                    _eval_one_arm(
                        full_sps, full_covs, test_tokens, arm_cfg, split, evaluator,
                        sample_n=n_tr, sample_seed=-1,
                    )
                )

            # 2) Low-sample covariance stability arms (Group F: N in {10, 20, 50} x seeds {0, 1, 2})
            for n_sub in LOW_N_LIST:
                for seed in LOW_N_SEEDS:
                    sps_sub, covs_sub, n_used = lown_stats[(n_sub, seed)]
                    for tag, solver, budget_kib in (
                        ("gptq_64k",   "gptq",        64.0),
                        ("rtn_64k",    "rtn_peak",    64.0),
                        ("oracle_64k", "fp32_oracle", 64.0),
                        ("gptq_16k",   "gptq",        16.0),
                        ("rtn_16k",    "rtn_peak",    16.0),
                    ):
                        arm_cfg = {
                            "arm": f"lown_N{n_sub}_s{seed}_{tag}",
                            "group": f"lown_N{n_sub}",
                            "bits": 4,
                            "solver": solver,
                            "budget_kib": budget_kib,
                            "gamma": S2_GAMMA,
                            "hessian_mode": "full",
                            "offdiag_lambda": 1.0,
                            "minor_strategy": "contiguous",
                        }
                        cat_rows.append(
                            _eval_one_arm(
                                sps_sub, covs_sub, test_tokens, arm_cfg, split, evaluator,
                                sample_n=n_used, sample_seed=seed,
                            )
                        )

            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = ckpt.with_suffix(".json.tmp")
            tmp_ckpt.write_text(json.dumps({
                "dataset": ds,
                "category": cat,
                "elapsed_s": round(perf_counter() - t0, 2),
                "rows": cat_rows,
            }, indent=2), encoding="utf-8")
            os.replace(tmp_ckpt, ckpt)
            collected_rows.extend(cat_rows)

            by_arm = {r["arm"]: r for r in cat_rows}
            print(
                f"{tag_prefix}   done {cat} in {perf_counter() - t0:.1f}s | "
                f"64k={by_arm['b4_gptq_64k']['aupro_05_pct']:.2f} "
                f"16k:gptq={by_arm['b4_gptq_16k']['aupro_05_pct']:.2f}/"
                f"cd={by_arm['b4_gptq_cd10_16k']['aupro_05_pct']:.2f}/"
                f"clip={by_arm['b4_rtn_mseclip_16k']['aupro_05_pct']:.2f}/"
                f"g64={by_arm['b4_rtn_group64_16k']['aupro_05_pct']:.2f} "
                f"N10={by_arm['lown_N10_s0_gptq_64k']['aupro_05_pct']:.2f}",
                flush=True,
            )
            del extracted, split, test_tokens, full_sps, full_covs, lown_stats, evaluator
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return collected_rows


def load_all_checkpoints(smoke_test: bool) -> list[dict]:
    from experiments.datasets.mvtec_visa import MVTEC_CATEGORIES, VISA_CATEGORIES

    expected = (
        [("mvtec_ad", "leather"), ("visa", "cashew")]
        if smoke_test
        else [("mvtec_ad", c) for c in MVTEC_CATEGORIES] + [("visa", c) for c in VISA_CATEGORIES]
    )
    all_rows, missing = [], []
    for ds, cat in expected:
        ckpt = OUT_DIR / "checkpoints" / ds / f"{cat}.json"
        if not ckpt.is_file():
            missing.append(f"{ds}/{cat}")
            continue
        all_rows.extend(json.loads(ckpt.read_text(encoding="utf-8"))["rows"])
    if missing:
        raise RuntimeError(f"Missing checkpoints: {missing}")
    return all_rows


def _aggregate_arm(all_rows: list[dict], arm: str) -> dict[str, Any] | None:
    mv = [r for r in all_rows if r["dataset"] == "mvtec_ad" and r["arm"] == arm]
    vi = [r for r in all_rows if r["dataset"] == "visa" and r["arm"] == arm]
    if not mv or not vi:
        return None
    keys = (
        "kib", "aupro_05_pct", "aupro_30_pct", "pixel_ap_pct", "image_auroc_pct",
        "cols_392", "cols_784", "obj_h_gamma", "obj_h_raw", "build_energy_ratio",
        "delta_spec_norm", "sigma_min_uhat",
        "mass_kept_frac", "mass_dropped_comp_frac", "mass_principal_frac",
        "energy_kept_frac", "energy_dropped_comp_frac", "energy_principal_frac",
        "pixel_snr", "mean_clip_alpha", "cd_passes_used", "encode_ms",
    )
    entry: dict[str, Any] = {}
    for key in keys:
        m_val = float(np.mean([float(r[key]) for r in mv]))
        v_val = float(np.mean([float(r[key]) for r in vi]))
        entry[key] = {
            "mvtec_ad": round(m_val, 5),
            "visa": round(v_val, 5),
            "dev27_macro": round(0.5 * (m_val + v_val), 5),
        }
    all_a = mv + vi
    entry["prop1_delta_lt_1_frac"] = f"{sum(int(r['prop1_delta_lt_1']) for r in all_a)}/{len(all_a)}"
    entry["prop1_bound_holds_frac"] = f"{sum(int(r['prop1_bound_holds']) for r in all_a)}/{len(all_a)}"
    return entry


def build_outputs(all_rows: list[dict], *, smoke_test: bool, elapsed_min: float, mode: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "per_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus else ["cpu"]

    summary: dict[str, Any] = {
        "smoke_test": bool(smoke_test),
        "mode": mode,
        "elapsed_min": round(elapsed_min, 2),
        "row_count": len(all_rows),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "gpus": gpu_names},
        "means": {},
        "lown_3seed_summary": {},
    }

    for cfg in MAIN_ARMS:
        agg = _aggregate_arm(all_rows, cfg["arm"])
        if agg is not None:
            summary["means"][cfg["arm"]] = agg

    # Low-N 3-seed aggregate (mean +/- SD across seeds 0..2)
    for n_sub in LOW_N_LIST:
        summary["lown_3seed_summary"][f"N{n_sub}"] = {}
        for tag in ("gptq_64k", "rtn_64k", "oracle_64k", "gptq_16k", "rtn_16k"):
            seed_aggs = [_aggregate_arm(all_rows, f"lown_N{n_sub}_s{s}_{tag}") for s in LOW_N_SEEDS]
            if all(a is not None for a in seed_aggs):
                aups = [a["aupro_05_pct"]["dev27_macro"] for a in seed_aggs]
                aps = [a["pixel_ap_pct"]["dev27_macro"] for a in seed_aggs]
                ratios = [a["build_energy_ratio"]["dev27_macro"] for a in seed_aggs]
                summary["lown_3seed_summary"][f"N{n_sub}"][tag] = {
                    "aupro5_mean": round(float(np.mean(aups)), 4),
                    "aupro5_sd": round(float(np.std(aups, ddof=1)), 4),
                    "pixel_ap_mean": round(float(np.mean(aps)), 4),
                    "pixel_ap_sd": round(float(np.std(aps, ddof=1)), 4),
                    "ratio_mean": round(float(np.mean(ratios)), 4),
                }

    if not smoke_test:
        parity = {}
        for arm, exp in EXPECTED_PARITY.items():
            if arm in summary["means"]:
                obs = summary["means"][arm]["aupro_05_pct"]["dev27_macro"]
                parity[arm] = {"observed": round(obs, 4), "expected": exp, "delta_pp": round(obs - exp, 4)}
        summary["parity_check"] = parity

        # Paired Holm-Wilcoxon families
        def _family(pairs: list[tuple[str, str, str]]) -> dict[str, Any]:
            diffs = {}
            for label, a_arm, b_arm in pairs:
                amap = {(r["dataset"], r["cls"]): float(r["aupro_05_pct"]) for r in all_rows if r["arm"] == a_arm}
                bmap = {(r["dataset"], r["cls"]): float(r["aupro_05_pct"]) for r in all_rows if r["arm"] == b_arm}
                keys = sorted(amap.keys())
                diffs[label] = np.array([amap[k] - bmap[k] for k in keys], dtype=np.float64)
            return paired_stats_family(diffs)

        summary["paired_strong_rtn_16k4"] = _family([
            ("gptq16k_minus_rtn_peak",      "b4_gptq_16k", "b4_rtn_peak_16k"),
            ("gptq16k_minus_rtn_mseclip",   "b4_gptq_16k", "b4_rtn_mseclip_16k"),
            ("gptq16k_minus_rtn_diaghclip", "b4_gptq_16k", "b4_rtn_diaghclip_16k"),
            ("gptq16k_minus_rtn_asym",      "b4_gptq_16k", "b4_rtn_asym_16k"),
            ("gptq16k_minus_rtn_group64",   "b4_gptq_16k", "b4_rtn_group64_16k"),
        ])
        summary["paired_strong_rtn_64k3"] = _family([
            ("gptq3b_minus_rtn_peak",       "b3_gptq_64k", "b3_rtn_peak_64k"),
            ("gptq3b_minus_rtn_mseclip",    "b3_gptq_64k", "b3_rtn_mseclip_64k"),
            ("gptq3b_minus_rtn_diaghclip",  "b3_gptq_64k", "b3_rtn_diaghclip_64k"),
            ("gptq3b_minus_rtn_asym",       "b3_gptq_64k", "b3_rtn_asym_64k"),
            ("gptq3b_minus_rtn_group64",    "b3_gptq_64k", "b3_rtn_group64_64k"),
        ])
        summary["paired_cd_optimality"] = _family([
            ("cd10_minus_gptq_16k4",        "b4_gptq_cd10_16k", "b4_gptq_16k"),
            ("gptq_minus_rtncd10_16k4",     "b4_gptq_16k",      "b4_rtn_cd10_16k"),
            ("cd10_minus_gptq_64k3",        "b3_gptq_cd10_64k", "b3_gptq_64k"),
            ("gptq_minus_rtncd10_64k3",     "b3_gptq_64k",      "b3_rtn_cd10_64k"),
            ("cd10_minus_gptq_64k2",        "b2_gptq_cd10_64k", "b2_gptq_64k"),
            ("gptq_minus_rtncd10_64k2",     "b2_gptq_64k",      "b2_rtn_cd10_64k"),
        ])
        summary["paired_projh_and_oracle"] = _family([
            ("fullh_minus_projh_64k",       "b4_gptq_64k",       "b4_gptq_projh_64k"),
            ("fullh_minus_projh_16k",       "b4_gptq_16k",       "b4_gptq_projh_16k"),
            ("strided_minus_contig_or16k",  "oracle_fp32_strided_16k", "oracle_fp32_contig_16k"),
            ("gptq16k_minus_contig_or16k",  "b4_gptq_16k",       "oracle_fp32_contig_16k"),
        ])

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build clean Markdown report
    md = [
        "# Tier 5 Dev-27: GPTQ Optimality, Stronger RTN, Oracle Mechanism & Low-Sample Stability",
        "",
        f"- Smoke: `{smoke_test}` | Mode: `{mode}` | Elapsed: `{summary['elapsed_min']} min` | GPUs: `{gpu_names}`",
        "",
    ]
    if "parity_check" in summary:
        md += ["## Parity Check vs. Locked Dev-27 Numbers", "| Arm | Observed | Expected | Delta (pp) |", "|---|---:|---:|---:|"]
        for arm, p in summary["parity_check"].items():
            md.append(f"| `{arm}` | {p['observed']:.2f} | {p['expected']:.2f} | {p['delta_pp']:+.3f} |")
        md.append("")

    def _add_table(title: str, arm_names: list[str], extra_decomp: bool = False) -> None:
        md.append(f"## {title}")
        if extra_decomp:
            md.append("| Arm | KiB | Cols | **AUP@5** | Pix.AP | Ratio | Mass(Keep/DropC/Princ) | Energy(Keep/DropC/Princ) | PixSNR |")
            md.append("|---|---:|---:|---:|---:|---:|---|---|---:|")
        else:
            md.append("| Arm | KiB | Cols | **AUP@5** | Pix.AP | I-AUC | Obj($H_\\gamma$) | Ratio | $\\sigma_{\\min}$ | Enc(ms) |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a in arm_names:
            if a not in summary["means"]:
                continue
            e = summary["means"][a]
            cols_s = f"{e['cols_392']['dev27_macro']:.0f}/{e['cols_784']['dev27_macro']:.0f}"
            if extra_decomp:
                mk = 100.0 * e["mass_kept_frac"]["dev27_macro"]
                md_c = 100.0 * e["mass_dropped_comp_frac"]["dev27_macro"]
                mp = 100.0 * e["mass_principal_frac"]["dev27_macro"]
                ek = 100.0 * e["energy_kept_frac"]["dev27_macro"]
                ed_c = 100.0 * e["energy_dropped_comp_frac"]["dev27_macro"]
                ep = 100.0 * e["energy_principal_frac"]["dev27_macro"]
                md.append(
                    f"| `{a}` | {e['kib']['dev27_macro']:.1f} | {cols_s} | "
                    f"**{e['aupro_05_pct']['dev27_macro']:.2f}** | {e['pixel_ap_pct']['dev27_macro']:.2f} | "
                    f"{e['build_energy_ratio']['dev27_macro']:.2f}x | "
                    f"{mk:.1f}% / {md_c:.1f}% / {mp:.2f}% | {ek:.1f}% / {ed_c:.1f}% / {ep:.1f}% | "
                    f"{e['pixel_snr']['dev27_macro']:.2f} |"
                )
            else:
                md.append(
                    f"| `{a}` | {e['kib']['dev27_macro']:.1f} | {cols_s} | "
                    f"**{e['aupro_05_pct']['dev27_macro']:.2f}** | {e['pixel_ap_pct']['dev27_macro']:.2f} | "
                    f"{e['image_auroc_pct']['dev27_macro']:.2f} | {e['obj_h_gamma']['dev27_macro']:.3f} | "
                    f"{e['build_energy_ratio']['dev27_macro']:.2f}x | {e['sigma_min_uhat']['dev27_macro']:.3f} | "
                    f"{e['encode_ms']['dev27_macro']:.1f} |"
                )
        md.append("")

    _add_table("Group A: Stronger RTN vs. GPTQ (64 KiB 4-bit, 16 KiB 4-bit, 64 KiB 3-bit)", [
        "b4_gptq_64k", "b4_rtn_peak_64k", "b4_rtn_mseclip_64k", "b4_rtn_group64_64k",
        "b4_gptq_16k", "b4_rtn_peak_16k", "b4_rtn_mseclip_16k", "b4_rtn_diaghclip_16k",
        "b4_rtn_asym_16k", "b4_rtn_group64_16k",
        "b3_gptq_64k", "b3_rtn_peak_64k", "b3_rtn_mseclip_64k", "b3_rtn_diaghclip_64k",
        "b3_rtn_asym_64k", "b3_rtn_group64_64k",
    ])
    _add_table("Group B: 1-Pass GPTQ vs. 10-Pass Coordinate Descent (16 KiB 4-bit, 64 KiB 3-bit & 2-bit)", [
        "b4_gptq_16k", "b4_gptq_cd10_16k", "b4_rtn_cd10_16k", "b4_rtn_peak_16k",
        "b3_gptq_64k", "b3_gptq_cd10_64k", "b3_rtn_cd10_64k", "b3_rtn_peak_64k",
        "b2_gptq_64k", "b2_gptq_cd10_64k", "b2_rtn_cd10_64k", "b2_rtn_peak_64k",
    ])
    _add_table("Group C & D: Projected Hessian, 16 KiB Gamma/Off-Diag Sensitivity & Table 7 16 KiB RTN", [
        "b4_gptq_64k", "b4_gptq_projh_64k", "b4_gptq_16k", "b4_gptq_projh_16k",
        "b4_gptq_16k_g0", "b4_gptq_16k_g1e4", "b4_gptq_16k_g1e3", "b4_gptq_16k_g1e1", "b4_gptq_16k_g1",
        "b4_gptq_16k_off025", "b4_gptq_16k_off050", "b4_gptq_16k_off075",
        "b3_gptq_16k", "b3_rtn_peak_16k", "b2_gptq_16k", "b2_rtn_peak_16k",
    ])
    _add_table("Group E: 16 KiB Oracle-Surpass Spectral Decomposition", [
        "oracle_fp32_contig_16k", "oracle_fp32_strided_16k", "b4_gptq_16k", "b4_gptq_cd10_16k", "b4_rtn_peak_16k",
        "oracle_fp32_contig_64k", "b4_gptq_64k", "b4_rtn_peak_64k",
    ], extra_decomp=True)

    md += ["## Group F: Low-Sample Covariance Stability (Dev-27, Mean +/- SD over 3 Seeds)"]
    md += ["| Train $N$ | Variant | AUP@5 (Mean ± SD) | Pix.AP (Mean ± SD) | Ratio |", "|---|---|---:|---:|---:|"]
    for n_sub in LOW_N_LIST:
        sub = summary["lown_3seed_summary"].get(f"N{n_sub}", {})
        for tag in ("oracle_64k", "gptq_64k", "rtn_64k", "gptq_16k", "rtn_16k"):
            if tag in sub:
                v = sub[tag]
                md.append(
                    f"| $N={n_sub}$ | `{tag}` | **{v['aupro5_mean']:.2f} ± {v['aupro5_sd']:.2f}** | "
                    f"{v['pixel_ap_mean']:.2f} ± {v['pixel_ap_sd']:.2f} | {v['ratio_mean']:.2f}x |"
                )
    md.append("")

    for fam_key in ("paired_strong_rtn_16k4", "paired_strong_rtn_64k3", "paired_cd_optimality", "paired_projh_and_oracle"):
        if fam_key in summary:
            md += [f"## Paired Holm-Wilcoxon: `{fam_key}`", "| Contrast | $\\Delta$ (pp) | 95% CI | Won | Holm $p$ | Verdict |", "|---|---:|---|---:|---:|---|"]
            for k, st in summary[fam_key].items():
                md.append(
                    f"| `{k}` | {st['delta_pp']:+.2f} | [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] | "
                    f"{st['won']}/{st['total']} | {st['p_holm']:.4f} | {st['verdict']} |"
                )
            md.append("")

    md_text = "\n".join(md) + "\n"
    (OUT_DIR / "summary.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)

    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(OUT_DIR)))
    print(f"DONE! Saved {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1024:.1f} KiB)", flush=True)


# ==============================================================================
# Fast Local CPU Self-Test (verifies all solvers, exact budgets, monotonic CD, Prop 1)
# ==============================================================================
def run_self_test(repo_dir_override: Path | None) -> int:
    ensure_deps_and_repo(repo_dir_override, install_deps=False)
    from experiments.streaming_pca import OnlineCovAccumulator

    print("=== Running Tier 5 Local CPU Self-Test (all 41 main arms on synthetic spectrum) ===", flush=True)
    rng = np.random.default_rng(123)
    d = 768
    spectra, covs_f64 = [], []
    for k_target in (580, 550):
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        idx = np.arange(1, d + 1, dtype=np.float64)
        lo, hi = 0.05, 2.5
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lam = idx ** (-mid)
            if float(np.sum(lam[:k_target]) / np.sum(lam)) < 0.99:
                lo = mid
            else:
                hi = mid
        std = np.sqrt((idx ** (-0.5 * (lo + hi))) * 12.0)
        z = (rng.standard_normal((2048, d)) * std[None, :]) @ q.T
        acc = OnlineCovAccumulator(d, device=torch.device("cpu"))
        acc.update(torch.from_numpy(z.astype(np.float32)).unsqueeze(0))
        sp, cov = acc.finalize(ev_threshold=0.99)
        spectra.append(sp)
        covs_f64.append(cov)

    dct_cache: dict[int, torch.Tensor] = {}
    res: dict[str, dict[str, Any]] = {}
    for arm_cfg in MAIN_ARMS:
        loaded, meta = build_loaded_bank_tier5(spectra, covs_f64, arm_cfg, torch.device("cpu"), dct_cache)
        if arm_cfg["solver"] != "fp32_oracle":
            assert meta["raw_bytes"] <= int(round(arm_cfg["budget_kib"] * 1024)), f"Budget overflow in {arm_cfg['arm']}"
        assert meta["prop1_bound_holds"] == 1, f"Prop 1 failed in {arm_cfg['arm']}"
        mass_sum = meta["mass_kept_frac"] + meta["mass_dropped_comp_frac"] + meta["mass_principal_frac"]
        eng_sum = meta["energy_kept_frac"] + meta["energy_dropped_comp_frac"] + meta["energy_principal_frac"]
        assert abs(mass_sum - 1.0) < 1e-4, f"Mass sum {mass_sum} != 1 in {arm_cfg['arm']}"
        assert abs(eng_sum - 1.0) < 1e-4, f"Energy sum {eng_sum} != 1 in {arm_cfg['arm']}"
        res[arm_cfg["arm"]] = meta

    # Verify strict monotonic decrease of tr(Delta^T H_gamma Delta) under CD
    for base, cd in (
        ("b4_gptq_16k", "b4_gptq_cd10_16k"),
        ("b4_rtn_peak_16k", "b4_rtn_cd10_16k"),
        ("b3_gptq_64k", "b3_gptq_cd10_64k"),
        ("b3_rtn_peak_64k", "b3_rtn_cd10_64k"),
        ("b2_gptq_64k", "b2_gptq_cd10_64k"),
        ("b2_rtn_peak_64k", "b2_rtn_cd10_64k"),
    ):
        o0, o1 = res[base]["obj_h_gamma"], res[cd]["obj_h_gamma"]
        assert o1 <= o0 + 1e-9, f"CD did not decrease obj: {base}={o0} -> {cd}={o1}"
        print(
            f"  [OK] {base:18s} obj={o0:8.3f} (ratio={res[base]['build_energy_ratio']:.2f}x, {res[base]['encode_ms']:.1f}ms) "
            f"-> {cd:18s} obj={o1:8.3f} (ratio={res[cd]['build_energy_ratio']:.2f}x, {res[cd]['encode_ms']:.1f}ms, "
            f"passes={res[cd]['cd_passes_used']:.1f})",
            flush=True,
        )

    for a in ("b4_gptq_16k", "b4_rtn_peak_16k", "b4_rtn_mseclip_16k", "b4_rtn_diaghclip_16k", "b4_rtn_asym_16k", "b4_rtn_group64_16k"):
        m = res[a]
        print(
            f"  [16K] {a:22s} | {m['raw_bytes']/1024:.2f} KiB | cols={m['cols_per_scale']} | "
            f"obj={m['obj_h_gamma']:.3f} | ratio={m['build_energy_ratio']:.2f}x | alpha={m['mean_clip_alpha']:.2f}",
            flush=True,
        )

    print("=== ALL 41 ARMS SELF-TEST PASSED! ===", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tier 5 Dev-27: GPTQ Optimality, Stronger RTN, Oracle Mystery & Low-N.")
    ap.add_argument("--dataset", choices=["all", "mvtec_ad", "visa"], default="all")
    ap.add_argument("--gpu", type=int, default=-1)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="Run leather + cashew only (~2-3 min)")
    ap.add_argument("--self-test", action="store_true", help="Instant local CPU math/solver unit test (~5s)")
    ap.add_argument("--repo-dir", type=str, default="", help="Optional local repo path (skip git clone)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-resume", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    repo_override = Path(args.repo_dir) if args.repo_dir else None
    if args.self_test:
        return run_self_test(repo_override)

    t_start = perf_counter()
    ensure_deps_and_repo(repo_override)

    if args.worker or args.dataset != "all":
        ds_list = ["mvtec_ad", "visa"] if args.dataset == "all" else [args.dataset]
        run_worker(
            ds_list, args.gpu,
            smoke_test=args.smoke_test, batch_size=args.batch_size,
            workers=args.workers, no_resume=args.no_resume,
        )
        return 0

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if n_gpus >= 2:
        mode = f"parallel_t4x2 ({n_gpus} GPUs)"
        from lasq_ad.features import load_dinov2_encoder
        from experiments.datasets.mvtec_visa import find_mvtec_root, find_visa_root
        ensure_datasets(find_mvtec_root, find_visa_root, ["mvtec_ad", "visa"])
        prewarm_dinov2(load_dinov2_encoder)

        base_cmd = [
            sys.executable, str(Path(__file__).resolve()), "--worker",
            "--batch-size", str(args.batch_size), "--workers", str(args.workers),
        ]
        if args.smoke_test:
            base_cmd.append("--smoke-test")
        if args.no_resume:
            base_cmd.append("--no-resume")
        if args.repo_dir:
            base_cmd += ["--repo-dir", args.repo_dir]

        p_mv = subprocess.Popen(base_cmd + ["--dataset", "mvtec_ad", "--gpu", "0"])
        p_vi = subprocess.Popen(base_cmd + ["--dataset", "visa", "--gpu", "1"])
        rc_mv, rc_vi = p_mv.wait(), p_vi.wait()
        if rc_mv != 0 or rc_vi != 0:
            raise RuntimeError(f"Worker failed: mvtec={rc_mv}, visa={rc_vi}")
    else:
        mode = "sequential_single_gpu" if n_gpus == 1 else "sequential_cpu"
        run_worker(
            ["mvtec_ad", "visa"], 0 if n_gpus == 1 else -1,
            smoke_test=args.smoke_test, batch_size=args.batch_size,
            workers=args.workers, no_resume=args.no_resume,
        )

    all_rows = load_all_checkpoints(smoke_test=args.smoke_test)
    build_outputs(all_rows, smoke_test=args.smoke_test, elapsed_min=(perf_counter() - t_start) / 60.0, mode=mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
