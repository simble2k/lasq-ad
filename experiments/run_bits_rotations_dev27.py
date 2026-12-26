"""
Kaggle GPU T4 x2 (auto-parallel) / T4 x1 script for Tier 3 Ablations (M3.1 & M3.2)
on Dev-27 (MVTec AD 15 + VisA 12, 100%-train, full-frame, 256x256 exact protocol):

  1. Bit-width vs. column-count sweep (Left-DCT, complement side, exact byte-packed budget):
       - 4-bit symmetric {-7..7}                 (386 B/col -> ~80 cols/scale @ 64 KiB)
         * b4_ldct_gptq_64k  (parity check vs 84.39%)
         * b4_ldct_rtn_64k   (parity check vs 83.72%)
         * b4_ldct_gptq_16k  (parity check vs 78.28%)
       - 3-bit symmetric {-3..3}                 (290 B/col -> ~106 cols/scale @ 64 KiB)
         * b3_ldct_gptq_64k, b3_ldct_rtn_64k, b3_ldct_gptq_16k
         * oracle_fp32_b3cols_64k (unquantized FP32 same-column oracle)
       - 2-bit mid-riser symmetric {-1.5,-0.5,+0.5,+1.5} (194 B/col -> ~159 cols/scale @ 64 KiB)
         * b2_ldct_gptq_64k, b2_ldct_rtn_64k, b2_ldct_gptq_16k
         * oracle_fp32_b2cols_64k (unquantized FP32 same-column oracle)
       Also logs ||Delta||_2 (spectral norm) & Proposition 1 check (||Delta||_2 < 1).

  2. Pre-quantization orthogonal rotation comparison at 64 KiB (4-bit, 386 B/col):
       - Block-Hadamard-256: blkdiag(H_256, H_256, H_256) / 16 (GPTQ4 & RTN4)
       - Haar Random Orthogonal (3 seeds: 0, 1, 2; GPTQ4 & RTN4) -> reports mean +/- SD
       - Compared directly against Left-DCT (b4_ldct_gptq_64k & b4_ldct_rtn_64k)

All 19 arms run in ONE single DINOv2-B/14 forward pass per class!
Auto T4 x2 parallelism:
  - GPU 0 runs MVTec AD (15 classes), GPU 1 runs VisA (12 classes) in parallel (~18-24 min).
  - Single GPU T4 runs sequentially (~25-32 min).

Outputs `/kaggle/working/tier3_bits_rotations_dev27.zip`:
  - `per_class.csv` (27 classes x 19 arms = 513 rows)
  - `summary.json` (macro means, 3-seed random-orth stats, paired Wilcoxon/Holm/Bootstrap CI)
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
OUT_DIR = WORK_ROOT / "tier3_bits_rotations_dev27"
OUT_ZIP = WORK_ROOT / "tier3_bits_rotations_dev27.zip"

# Conservative container overhead matching SC3B header + 32B slack in lasq_ad/bank.py
# Exact per-class overhead is computed dynamically from _estimate_fixed_overhead_bytes when available.
DEFAULT_HEADER_OVERHEAD_BYTES = 704  # ~670 B JSON header + 32 B safety margin
S2_GAMMA = 0.01

# Arm specs: (arm_name, group, bits, rot_type, rot_seed, solver, budget_kib)
# solver in {"gptq", "rtn", "fp32_oracle"}
ARMS: tuple[tuple[str, str, int, str, int, str, float], ...] = (
    # --- Bit-width sweep @ 64 KiB (Left-DCT) ---
    ("b4_ldct_gptq_64k",      "bits_64k", 4, "dct",    0, "gptq",        64.0),
    ("b4_ldct_rtn_64k",       "bits_64k", 4, "dct",    0, "rtn",         64.0),
    ("b3_ldct_gptq_64k",      "bits_64k", 3, "dct",    0, "gptq",        64.0),
    ("b3_ldct_rtn_64k",       "bits_64k", 3, "dct",    0, "rtn",         64.0),
    ("b2_ldct_gptq_64k",      "bits_64k", 2, "dct",    0, "gptq",        64.0),
    ("b2_ldct_rtn_64k",       "bits_64k", 2, "dct",    0, "rtn",         64.0),
    ("oracle_fp32_b3cols_64k","oracle",   3, "none",   0, "fp32_oracle", 64.0),
    ("oracle_fp32_b2cols_64k","oracle",   2, "none",   0, "fp32_oracle", 64.0),
    # --- Bit-width check @ 16 KiB (Left-DCT, GPTQ) ---
    ("b4_ldct_gptq_16k",      "bits_16k", 4, "dct",    0, "gptq",        16.0),
    ("b3_ldct_gptq_16k",      "bits_16k", 3, "dct",    0, "gptq",        16.0),
    ("b2_ldct_gptq_16k",      "bits_16k", 2, "dct",    0, "gptq",        16.0),
    # --- Rotation comparison @ 64 KiB (4-bit) ---
    ("rot_had256_gptq4_64k",  "rot_64k",  4, "had256", 0, "gptq",        64.0),
    ("rot_had256_rtn4_64k",   "rot_64k",  4, "had256", 0, "rtn",         64.0),
    ("rot_rand0_gptq4_64k",   "rot_64k",  4, "rand",   0, "gptq",        64.0),
    ("rot_rand1_gptq4_64k",   "rot_64k",  4, "rand",   1, "gptq",        64.0),
    ("rot_rand2_gptq4_64k",   "rot_64k",  4, "rand",   2, "gptq",        64.0),
    ("rot_rand0_rtn4_64k",    "rot_64k",  4, "rand",   0, "rtn",         64.0),
    ("rot_rand1_rtn4_64k",    "rot_64k",  4, "rand",   1, "rtn",         64.0),
    ("rot_rand2_rtn4_64k",    "rot_64k",  4, "rand",   2, "rtn",         64.0),
)

EXPECTED_PARITY = {
    "b4_ldct_gptq_64k": 84.39,
    "b4_ldct_rtn_64k":  83.72,
    "b4_ldct_gptq_16k": 78.28,
}

CSV_COLS = [
    "dataset", "cls", "arm", "group", "bits", "rot_type", "rot_seed", "solver",
    "budget_kib", "kib", "aupro_05_pct", "aupro_30_pct", "pixel_ap_pct",
    "image_auroc_pct", "small_aupro_05_pct", "cols_392", "cols_784",
    "delta_spec_norm", "sigma_min_uhat", "orthonorm_fro_err",
    "build_energy_ratio", "prop1_delta_lt_1", "prop1_bound_holds",
    "load_ms", "n_train", "n_test",
]


# ==============================================================================
# Orthogonal Rotation Matrices (Exact float64)
# ==============================================================================
def dct2_matrix_f64(d: int) -> torch.Tensor:
    a = torch.arange(d, dtype=torch.float64)[:, None]
    j = torch.arange(d, dtype=torch.float64)[None, :]
    t = torch.cos(math.pi * (2.0 * j + 1.0) * a / (2.0 * d))
    scale = torch.full((d, 1), math.sqrt(2.0 / d), dtype=torch.float64)
    scale[0, 0] = math.sqrt(1.0 / d)
    return scale * t


def sylvester_hadamard_f64(n: int) -> torch.Tensor:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of 2, got {n}")
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def block_hadamard_matrix_f64(d: int, block_size: int = 256) -> torch.Tensor:
    """Exact blkdiag(H_b, ..., H_b) / sqrt(b) for d divisible by block_size (768 = 3 x 256)."""
    if d % block_size != 0:
        raise ValueError(f"Dimension {d} is not divisible by block_size {block_size}")
    hb = sylvester_hadamard_f64(block_size)
    n_blocks = d // block_size
    out = torch.zeros((d, d), dtype=torch.float64)
    for b in range(n_blocks):
        s = b * block_size
        out[s : s + block_size, s : s + block_size] = hb
    return out


def random_orthogonal_matrix_f64(d: int, seed: int) -> torch.Tensor:
    """Haar-distributed random orthogonal matrix via QR with positive R diagonal."""
    gen = torch.Generator(device="cpu").manual_seed(202600 + int(seed))
    g = torch.randn((d, d), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g, mode="reduced")
    diag_sign = torch.sign(torch.diag(r))
    diag_sign[diag_sign == 0] = 1.0
    return q * diag_sign[None, :]


def get_rotation_matrix(rot_type: str, d: int, seed: int, cache: dict) -> torch.Tensor:
    key = (rot_type, d, int(seed))
    if key not in cache:
        if rot_type == "dct":
            cache[key] = dct2_matrix_f64(d)
        elif rot_type == "had256":
            cache[key] = block_hadamard_matrix_f64(d, block_size=256)
        elif rot_type == "rand":
            cache[key] = random_orthogonal_matrix_f64(d, seed=seed)
        elif rot_type == "none":
            cache[key] = torch.eye(d, dtype=torch.float64)
        else:
            raise ValueError(f"Unknown rot_type: {rot_type}")
    return cache[key]


# ==============================================================================
# Bit-Packed Serialization & Generalized b-bit (2 / 3 / 4-bit) GPTQ / RTN
# ==============================================================================
def bytes_per_col_nbits(dim: int, bits: int) -> int:
    """Bit-packed column codes ceil(D * bits / 8) + 2 B FP16 per-column scale."""
    return (dim * bits + 7) // 8 + 2


def pack_unsigned_nbits(u_codes: np.ndarray, bits: int) -> bytes:
    """Bit-pack unsigned integer codes in [0, 2^bits - 1] (shape (D, m)) column-major."""
    u = np.ascontiguousarray(u_codes.T, dtype=np.uint32)  # (m, D)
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
        row = u[col_idx]
        for val in row.tolist():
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


def _cholesky_upper_inv_f64(h_p: torch.Tensor) -> torch.Tensor:
    """Compute upper-triangular R (float64) such that R^T R = H_p^{-1}."""
    d = h_p.shape[0]
    eye = torch.eye(d, dtype=torch.float64)
    jitter = 0.0
    for attempt in range(8):
        try:
            h_try = h_p if jitter == 0.0 else (h_p + jitter * eye)
            l_chol = torch.linalg.cholesky(h_try)
            # H_p = L L^T => H_p^{-1} = L^{-T} L^{-1} => R = L^{-1} is lower?
            # Wait: we need R upper-triangular with R^T R = H_p^{-1}.
            # Use standard GPTQ upper Cholesky of H_p^{-1}:
            h_inv = torch.cholesky_inverse(l_chol)
            h_inv = 0.5 * (h_inv + h_inv.T)
            r_upper = torch.linalg.cholesky(h_inv, upper=True)
            return r_upper
        except RuntimeError:
            tr_scale = float(torch.trace(h_p).item()) / max(d, 1)
            jitter = max(tr_scale * (1e-6 * (10.0 ** attempt)), 1e-8)
    raise RuntimeError("Failed Cholesky factorization of H_gamma")


def allocate_equal_budget_cols(
    dims: list[int],
    max_cols_per_scale: list[int],
    bits: int,
    budget_kib: float,
    header_bytes: int,
) -> tuple[list[int], int]:
    """Exact byte-budget column allocation (equal across scales, capped at D - k_s)."""
    budget_bytes = int(round(budget_kib * 1024.0))
    means_bytes = sum(2 * d for d in dims)  # FP16 mean per scale
    fixed_bytes = int(header_bytes) + means_bytes
    avail = max(0, budget_bytes - fixed_bytes)
    n_scales = len(dims)
    bpc = [bytes_per_col_nbits(d, bits) for d in dims]

    # Split remaining bytes evenly across scales, then redistribute unused slack if one scale caps out.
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
            # Greedily assign any leftover single columns round-robin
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


def quantize_columns_general(
    u_true: torch.Tensor,
    cov_f64: torch.Tensor,
    rot_f64: torch.Tensor,
    *,
    bits: int,
    solver: str,
    gamma: float = S2_GAMMA,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, dict[str, float]]:
    """Quantize U_m (D, m) in rotated space W = T U_m under b-bit symmetric (3/4-bit) or
    mid-riser symmetric 4-level (2-bit) quantization with exact GPTQ or RTN.

    Returns:
      u_hat_f64: decoded basis T^T W_hat before QR, shape (D, m) float64
      u_codes:   unsigned codes in [0, 2^bits - 1], shape (D, m) uint8
      scales_16: FP16 per-column scales, shape (m,) float16
      diag:      dict with delta_spec_norm, sigma_min_uhat, prop1_delta_lt_1
    """
    d, m = u_true.shape
    if m == 0:
        empty_f64 = torch.zeros((d, 0), dtype=torch.float64)
        return (
            empty_f64,
            torch.zeros((d, 0), dtype=torch.uint8),
            torch.zeros((0,), dtype=torch.float16),
            {"delta_spec_norm": 0.0, "sigma_min_uhat": 1.0, "prop1_delta_lt_1": True},
        )
    u_d = u_true.detach().cpu().double()
    w = rot_f64 @ u_d  # (D, m)
    c_d = 0.5 * (cov_f64.detach().cpu().double() + cov_f64.detach().cpu().double().T)

    if bits == 4:
        qmax = 7.0
        scales_16_t = (w.abs().amax(dim=0) / qmax).clamp_min(1e-7).to(torch.float16)
        s_eff = scales_16_t.float().double()  # (m,)

        def _round_row(x_row: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q_s = torch.clamp(torch.round(x_row / s_eff), -7.0, 7.0)
            u_c = (q_s + 8.0).to(torch.uint8)  # maps [-7,7] -> [1,15] in 4-bit unsigned
            return q_s * s_eff, u_c

    elif bits == 3:
        qmax = 3.0
        scales_16_t = (w.abs().amax(dim=0) / qmax).clamp_min(1e-7).to(torch.float16)
        s_eff = scales_16_t.float().double()

        def _round_row(x_row: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q_s = torch.clamp(torch.round(x_row / s_eff), -3.0, 3.0)
            u_c = (q_s + 4.0).to(torch.uint8)  # maps [-3,3] -> [1,7] in 3-bit unsigned
            return q_s * s_eff, u_c

    elif bits == 2:
        # 4-level mid-riser symmetric: {-1.5, -0.5, +0.5, +1.5} * delta, delta = (2/3) * ||w||_inf
        # Zero-bias, uses all 4 states, 1 FP16 scale/col (no zero-point overhead).
        scales_16_t = (w.abs().amax(dim=0) * (2.0 / 3.0)).clamp_min(1e-7).to(torch.float16)
        s_eff = scales_16_t.float().double()

        def _round_row(x_row: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            u_c = torch.clamp(torch.round(x_row / s_eff + 1.5), 0.0, 3.0)
            w_q = (u_c - 1.5) * s_eff
            return w_q, u_c.to(torch.uint8)
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")

    if solver == "rtn":
        w_hat = torch.empty_like(w)
        u_codes = torch.empty((d, m), dtype=torch.uint8)
        for i in range(d):
            w_hat[i], u_codes[i] = _round_row(w[i])
    elif solver == "gptq":
        h = rot_f64 @ c_d @ rot_f64.T
        h = 0.5 * (h + h.T)
        damp = gamma * (float(torch.trace(c_d).item()) / float(d))
        h_g = h + damp * torch.eye(d, dtype=torch.float64)
        # Permute rows/cols by decreasing diag(H_gamma) (matches Algorithm 1)
        perm = torch.argsort(torch.diag(h_g), descending=True, stable=True)
        inv_perm = torch.argsort(perm)
        h_p = h_g[perm][:, perm]
        r_up = _cholesky_upper_inv_f64(h_p)
        w_work = w[perm].clone()
        w_hat_p = torch.empty_like(w_work)
        u_codes_p = torch.empty((d, m), dtype=torch.uint8)

        for i in range(d):
            w_q, u_c = _round_row(w_work[i])
            w_hat_p[i] = w_q
            u_codes_p[i] = u_c
            err = w_work[i] - w_q  # (m,)
            if i + 1 < d:
                coeff = r_up[i, i + 1 :] / r_up[i, i]  # (d - i - 1,)
                w_work[i + 1 :] -= coeff[:, None] * err[None, :]

        w_hat = w_hat_p[inv_perm]
        u_codes = u_codes_p[inv_perm]
    else:
        raise ValueError(f"Unsupported solver={solver}")

    delta = w_hat - w
    delta_spec_norm = float(torch.linalg.matrix_norm(delta, ord=2).item())
    u_hat = rot_f64.T @ w_hat
    svals = torch.linalg.svdvals(u_hat)
    sigma_min = float(svals[-1].item()) if svals.numel() > 0 else 0.0

    # Verify exact bit-pack round-trip on the encoded array
    packed = pack_unsigned_nbits(u_codes.numpy(), bits)
    unpacked = unpack_unsigned_nbits(packed, d, m, bits)
    assert np.array_equal(unpacked, u_codes.numpy()), f"{bits}-bit pack/unpack mismatch!"

    return u_hat, u_codes.numpy(), scales_16_t.numpy(), {
        "delta_spec_norm": delta_spec_norm,
        "sigma_min_uhat": sigma_min,
        "prop1_delta_lt_1": float(delta_spec_norm < 1.0),
    }


def build_loaded_bank_from_arm(
    spectra: list,
    covs_f64: list[torch.Tensor],
    *,
    bits: int,
    rot_type: str,
    rot_seed: int,
    solver: str,
    budget_kib: float,
    device: torch.device,
    rot_cache: dict,
    header_bytes: int = DEFAULT_HEADER_OVERHEAD_BYTES,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a bank dict directly compatible with `lasq_ad.scoring.score_multiscale_bank`."""
    dims = [int(sp.dim) for sp in spectra]
    # Complement side (matches LASQ-AD on DINOv2-B where k_s > D - k_s on 27/27 classes)
    max_cols = [int(sp.dim - sp.k_top) for sp in spectra]
    cols_per_scale, total_bytes = allocate_equal_budget_cols(
        dims, max_cols, bits, budget_kib, header_bytes
    )

    t0 = perf_counter()
    heads = []
    max_delta_norm = 0.0
    min_sigma = float("inf")
    max_ortho_err = 0.0
    ratios = []
    prop1_all_lt_1 = True
    prop1_all_holds = True

    for sp, cov_f64, m_s in zip(spectra, covs_f64, cols_per_scale):
        d = int(sp.dim)
        # Smallest m_s eigenvectors (lowest-variance complement tail)
        u_true = sp.evecs[:, d - m_s : d].detach().cpu().double()
        mu_f32 = sp.mu.detach().cpu().to(torch.float16).float().to(device)
        c_d = 0.5 * (cov_f64.detach().cpu().double() + cov_f64.detach().cpu().double().T)

        if solver == "fp32_oracle":
            q_d = u_true
            delta_norm = 0.0
            sig_min = 1.0
            ortho_err = float(torch.linalg.matrix_norm(q_d.T @ q_d - torch.eye(m_s, dtype=torch.float64), ord="fro").item())
            exact_e = float(torch.trace(u_true.T @ c_d @ u_true).item())
            post_e = float(torch.trace(q_d.T @ c_d @ q_d).item())
            ratio = post_e / max(exact_e, 1e-12)
            bound_ok = True
            delta_lt_1 = True
        else:
            rot_f64 = get_rotation_matrix(rot_type, d, rot_seed, rot_cache)
            u_hat, _, _, qdiag = quantize_columns_general(
                u_true, c_d, rot_f64, bits=bits, solver=solver, gamma=S2_GAMMA
            )
            delta_norm = qdiag["delta_spec_norm"]
            sig_min = qdiag["sigma_min_uhat"]
            delta_lt_1 = bool(delta_norm < 1.0)
            # Load-time reduced QR orthonormalization (matches LASQ-AD decode)
            q_d, _ = torch.linalg.qr(u_hat, mode="reduced")
            ortho_err = float(torch.linalg.matrix_norm(q_d.T @ q_d - torch.eye(m_s, dtype=torch.float64), ord="fro").item())
            exact_e = float(torch.trace(u_true.T @ c_d @ u_true).item())
            post_e = float(torch.trace(q_d.T @ c_d @ q_d).item())
            ratio = post_e / max(exact_e, 1e-12)
            # Verify Proposition 1 upper bound: post_e - exact_e <= tr(Delta^T H Delta) / sigma_min(U_hat)^2
            err_u = u_hat - u_true
            num_bound = float(torch.trace(err_u.T @ c_d @ err_u).item())
            rhs = num_bound / max(sig_min * sig_min, 1e-12)
            bound_ok = (post_e - exact_e) <= (rhs + 1e-6 * max(1.0, abs(rhs)))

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

    load_ms = (perf_counter() - t0) * 1000.0
    if solver == "fp32_oracle":
        # Report uncompressed FP32 size for transparency while recording target budget
        reported_bytes = sum(2 * d + 4 * d * m_s for d, m_s in zip(dims, cols_per_scale))
    else:
        reported_bytes = total_bytes

    loaded = {
        "header": {"sw": [0.4, 0.6], "version": "tier3"},
        "heads": heads,
        "load_ms": load_ms,
    }
    meta = {
        "raw_bytes": reported_bytes,
        "cols_per_scale": cols_per_scale,
        "delta_spec_norm": round(max_delta_norm, 5),
        "sigma_min_uhat": round(min_sigma, 5),
        "orthonorm_fro_err": round(max_ortho_err, 6),
        "build_energy_ratio": round(float(np.mean(ratios)), 4),
        "prop1_delta_lt_1": int(prop1_all_lt_1),
        "prop1_bound_holds": int(prop1_all_holds),
        "load_ms": round(load_ms, 3),
    }
    return loaded, meta


# ==============================================================================
# Paired Statistical Tests (Bootstrap 95% CI + Wilcoxon + Holm, +/- 0.5 pp margin)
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

    # Holm-Bonferroni correction across family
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
            verdict = "better" if out[k]["delta_pp"] > 0 else "worse"
        else:
            verdict = "inconclusive"
        out[k]["verdict"] = verdict
    return out


# ==============================================================================
# Repo & Dataset Setup (Reuses official lasq-ad)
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
# Worker Loop (Exact Dev-27 100%-train 256x256 protocol)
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
    from experiments.run_ablation_100pct import (
        _eval_scores_and_maps,
        extract_single_pass_train_and_test,
    )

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
    rot_cache: dict = {}
    collected_rows: list[dict] = []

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
                print(f"{tag_prefix} [{ds} {idx}/{len(cats)}] {cat}: resumed", flush=True)
                continue

            t0 = perf_counter()
            split = loader(roots[ds], cat, mask_size=(256, 256))
            print(
                f"{tag_prefix} [{ds} {idx}/{len(cats)}] {cat}: train={len(split.train_paths)}, "
                f"test={len(split.test_paths)} ...",
                flush=True,
            )
            extracted = extract_single_pass_train_and_test(
                split.train_paths,
                split.test_paths,
                encoder,
                device,
                need_blocks=False,
                need_resolutions=False,
                batch_size=batch_size,
                workers=workers,
                ev_threshold=0.99,
            )
            spectra, _, covs_f64 = extracted["main_stats"]["mid_5_8"]
            test_tokens = extracted["test_main"]["mid_5_8"]
            evaluator = ExtendedLocalization(split.masks).on_device(device)

            cat_rows: list[dict] = []
            for arm, group, bits, rot_type, rot_seed, solver, budget_kib in ARMS:
                loaded, meta = build_loaded_bank_from_arm(
                    spectra,
                    covs_f64,
                    bits=bits,
                    rot_type=rot_type,
                    rot_seed=rot_seed,
                    solver=solver,
                    budget_kib=budget_kib,
                    device=device,
                    rot_cache=rot_cache,
                )
                img_scores, maps = score_multiscale_bank(test_tokens, loaded, device, out_size=(256, 256))
                c0, c1 = meta["cols_per_scale"][0], meta["cols_per_scale"][1]
                eval_row = _eval_scores_and_maps(
                    arm,
                    split.dataset,
                    split.category,
                    img_scores,
                    maps,
                    meta["raw_bytes"],
                    0,
                    meta["load_ms"],
                    hashlib.sha256(f"{ds}:{cat}:{arm}".encode()).hexdigest()[:16],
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
                row = {
                    "dataset": split.dataset,
                    "cls": split.category,
                    "arm": arm,
                    "group": group,
                    "bits": bits,
                    "rot_type": rot_type,
                    "rot_seed": rot_seed,
                    "solver": solver,
                    "budget_kib": budget_kib,
                    "kib": round(meta["raw_bytes"] / 1024.0, 2),
                    "aupro_05_pct": eval_row["aupro_05_pct"],
                    "aupro_30_pct": eval_row["aupro_30_pct"],
                    "pixel_ap_pct": eval_row["pixel_ap_pct"],
                    "image_auroc_pct": eval_row["image_auroc_pct"],
                    "small_aupro_05_pct": eval_row["small_aupro_05_pct"],
                    "cols_392": c0,
                    "cols_784": c1,
                    "delta_spec_norm": meta["delta_spec_norm"],
                    "sigma_min_uhat": meta["sigma_min_uhat"],
                    "orthonorm_fro_err": meta["orthonorm_fro_err"],
                    "build_energy_ratio": meta["build_energy_ratio"],
                    "prop1_delta_lt_1": meta["prop1_delta_lt_1"],
                    "prop1_bound_holds": meta["prop1_bound_holds"],
                    "load_ms": meta["load_ms"],
                    "n_train": len(split.train_paths),
                    "n_test": len(split.test_paths),
                }
                cat_rows.append(row)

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
                f"4b={by_arm['b4_ldct_gptq_64k']['aupro_05_pct']:.2f} "
                f"3b={by_arm['b3_ldct_gptq_64k']['aupro_05_pct']:.2f} "
                f"2b={by_arm['b2_ldct_gptq_64k']['aupro_05_pct']:.2f} "
                f"had={by_arm['rot_had256_gptq4_64k']['aupro_05_pct']:.2f} "
                f"rand0={by_arm['rot_rand0_gptq4_64k']['aupro_05_pct']:.2f}",
                flush=True,
            )
            del extracted, split, test_tokens, spectra, covs_f64, evaluator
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
    }

    for arm, *_ in ARMS:
        mv = [r for r in all_rows if r["dataset"] == "mvtec_ad" and r["arm"] == arm]
        vi = [r for r in all_rows if r["dataset"] == "visa" and r["arm"] == arm]
        if not mv or not vi:
            continue
        entry: dict[str, Any] = {}
        for key in ("kib", "aupro_05_pct", "aupro_30_pct", "pixel_ap_pct", "image_auroc_pct",
                    "cols_392", "cols_784", "delta_spec_norm", "build_energy_ratio"):
            m_val = float(np.mean([float(r[key]) for r in mv]))
            v_val = float(np.mean([float(r[key]) for r in vi]))
            entry[key] = {
                "mvtec_ad": round(m_val, 4),
                "visa": round(v_val, 4),
                "dev27_macro": round(0.5 * (m_val + v_val), 4),
            }
        all_a = mv + vi
        entry["prop1_delta_lt_1_frac"] = f"{sum(int(r['prop1_delta_lt_1']) for r in all_a)}/{len(all_a)}"
        entry["prop1_bound_holds_frac"] = f"{sum(int(r['prop1_bound_holds']) for r in all_a)}/{len(all_a)}"
        summary["means"][arm] = entry

    # 3-seed random orthogonal aggregate (mean +/- SD across seeds 0..2)
    for solver_tag in ("gptq4", "rtn4"):
        seed_arms = [f"rot_rand{s}_{solver_tag}_64k" for s in (0, 1, 2)]
        if all(a in summary["means"] for a in seed_arms):
            vals = [summary["means"][a]["aupro_05_pct"]["dev27_macro"] for a in seed_arms]
            aps = [summary["means"][a]["pixel_ap_pct"]["dev27_macro"] for a in seed_arms]
            summary[f"rand_orth_{solver_tag}_3seed"] = {
                "aupro5_mean": round(float(np.mean(vals)), 4),
                "aupro5_sd": round(float(np.std(vals, ddof=1)), 4),
                "pixel_ap_mean": round(float(np.mean(aps)), 4),
                "pixel_ap_sd": round(float(np.std(aps, ddof=1)), 4),
            }

    if not smoke_test:
        parity = {}
        for arm, exp in EXPECTED_PARITY.items():
            if arm in summary["means"]:
                obs = summary["means"][arm]["aupro_05_pct"]["dev27_macro"]
                parity[arm] = {"observed": obs, "expected": exp, "delta_pp": round(obs - exp, 4)}
        summary["parity_check"] = parity

        # Paired tests vs LASQ-AD 64 KiB (27 classes)
        ref_map = {(r["dataset"], r["cls"]): float(r["aupro_05_pct"]) for r in all_rows if r["arm"] == "b4_ldct_gptq_64k"}
        cmp_arms = [
            "b3_ldct_gptq_64k", "b2_ldct_gptq_64k", "b4_ldct_rtn_64k",
            "rot_had256_gptq4_64k", "rot_rand0_gptq4_64k",
        ]
        diffs = {}
        for ca in cmp_arms:
            amap = {(r["dataset"], r["cls"]): float(r["aupro_05_pct"]) for r in all_rows if r["arm"] == ca}
            keys = sorted(ref_map.keys())
            diffs[f"lasq4_minus_{ca}"] = np.array([ref_map[k] - amap[k] for k in keys], dtype=np.float64)
        summary["paired_stats_vs_lasq64k"] = paired_stats_family(diffs)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Tier 3 Dev-27: Bit-Width (2/3/4-bit) & Orthogonal Rotation Ablation",
        "",
        f"- Smoke: `{smoke_test}` | Mode: `{mode}` | Elapsed: `{summary['elapsed_min']} min` | GPUs: `{gpu_names}`",
        "",
        "| Arm | KiB | Cols (392/784) | **Dev-27 AUP@5** | Pix.AP | I-AUC | Ratio | $\\|\\Delta\\|_2$ | $\\|\\Delta\\|_2<1$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, *_ in ARMS:
        if arm not in summary["means"]:
            continue
        e = summary["means"][arm]
        md.append(
            f"| `{arm}` | {e['kib']['dev27_macro']:.1f} | "
            f"{e['cols_392']['dev27_macro']:.0f}/{e['cols_784']['dev27_macro']:.0f} | "
            f"**{e['aupro_05_pct']['dev27_macro']:.2f}** | "
            f"{e['pixel_ap_pct']['dev27_macro']:.2f} | {e['image_auroc_pct']['dev27_macro']:.2f} | "
            f"{e['build_energy_ratio']['dev27_macro']:.2f}x | {e['delta_spec_norm']['dev27_macro']:.3f} | "
            f"{e['prop1_delta_lt_1_frac']} |"
        )
    if "paired_stats_vs_lasq64k" in summary:
        md += ["", "## Paired Wilcoxon + Holm (LASQ-AD 4-bit DCT minus row, 27 classes)"]
        md += ["| Contrast | $\\Delta$ (pp) | 95% CI | Won | Holm $p$ | Verdict |", "|---|---:|---|---:|---:|---|"]
        for k, st in summary["paired_stats_vs_lasq64k"].items():
            md.append(
                f"| `{k}` | {st['delta_pp']:+.2f} | [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] | "
                f"{st['won']}/{st['total']} | {st['p_holm']:.4f} | {st['verdict']} |"
            )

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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tier 3 Dev-27: 2/3/4-bit & Rotation Ablation (auto T4 x2).")
    ap.add_argument("--dataset", choices=["all", "mvtec_ad", "visa"], default="all")
    ap.add_argument("--gpu", type=int, default=-1)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="Run leather + cashew only (~2 min)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--repo-dir", type=str, default="", help="Optional local checkout of lasq-ad")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    t_start = perf_counter()
    ensure_deps_and_repo(Path(args.repo_dir) if args.repo_dir else None)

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
            base_cmd.extend(["--repo-dir", args.repo_dir])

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
