"""Per-column quantizers for basis matrices.

Sources (copied verbatim, numerics unchanged):
  sc203_bplus/subspace_codec.py           quantize_int8_columns, dequantize_int8_columns,
                                          quantize_pack_int4_columns, unpack_dequant_int4_columns,
                                          bytes_per_column
  sc203_bplus/runners/stage7_v3_optim.py  _pack_int4_signed, _compute_gptq_upper_inv_factor,
                                          S2_GAMMA
  sc203_bplus/stage8_mechanisms.py        _build_hessian_in_transform_space,
                                          _choose_s1_clipped_scales,
                                          quantize_s2_gptq_generalized (here: quantize_int4_columns)

Storage format shared by every INT4 method: signed codes in [-7, 7] packed two
rows per byte, plus one FP16 scale per column. So RTN4, Clip4 and GPTQ4 cost
exactly the same bytes; they only differ in *which* codes are written.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .rotation import dct2_matrix

S2_GAMMA = 0.01  # GPTQ damping: gamma * trace(Sigma) / D added to the Hessian diagonal
S1_ALPHAS: tuple[float, ...] = (1.00, 0.95, 0.90, 0.80, 0.70, 0.65, 0.60)  # MSE-clip grid


# --------------------------------------------------------------------------- INT8
def quantize_int8_columns(matrix: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-column INT8 quantization in [-127, 127] with FP16 column scales."""
    x = matrix.float()
    if x.shape[1] == 0:
        return np.zeros((x.shape[0], 0), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    scales_f32 = (x.abs().amax(dim=0) / 127.0).clamp_min(1e-7)
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp_min(1e-7)
    q = (x / scales_eff[None, :]).round().clamp(-127, 127).to(torch.int8)
    return q.cpu().numpy(), scales_fp16.cpu().numpy()


def dequantize_int8_columns(q: np.ndarray, scales: np.ndarray, device: torch.device) -> torch.Tensor:
    q_t = torch.as_tensor(q, device=device, dtype=torch.float32)
    s_t = torch.as_tensor(scales, device=device, dtype=torch.float32)
    return q_t * s_t[None, :]


# --------------------------------------------------------------------------- INT4 (RTN, float32 path)
def quantize_pack_int4_columns(matrix: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-column signed INT4 in [-7, 7] packed 2 rows per uint8 byte."""
    x = matrix.float()
    dim, cols = int(x.shape[0]), int(x.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return np.zeros((packed_rows, 0), dtype=np.uint8), np.zeros((0,), dtype=np.float16)

    scales_f32 = (x.abs().amax(dim=0) / 7.0).clamp_min(1e-7)
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp_min(1e-7)
    q_signed = (x / scales_eff[None, :]).round().clamp(-7, 7).to(torch.int16)
    # Shift [-7, 7] -> [1, 15] so nibble 0 is unused/padding and 8 represents exact 0
    q_u8 = (q_signed + 8).to(torch.uint8).cpu().numpy()
    if dim % 2 == 1:
        pad = np.full((1, cols), 8, dtype=np.uint8)
        q_u8 = np.concatenate([q_u8, pad], axis=0)
    low = q_u8[0::2, :] & 0x0F
    high = (q_u8[1::2, :] & 0x0F) << 4
    packed = (low | high).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales_fp16.cpu().numpy())


def unpack_dequant_int4_columns(
    packed: np.ndarray,
    scales: np.ndarray,
    dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Unpack 2 rows per uint8 byte and dequantize signed [-7, 7] columns to FP32."""
    cols = int(packed.shape[1])
    if cols == 0:
        return torch.zeros((dim, 0), device=device, dtype=torch.float32)
    p = torch.as_tensor(packed, device=device, dtype=torch.uint8)
    low = (p & 0x0F).to(torch.int16) - 8
    high = ((p >> 4) & 0x0F).to(torch.int16) - 8
    # Interleave even and odd rows back to (2*packed_rows, cols)
    out = torch.empty((p.shape[0] * 2, cols), device=device, dtype=torch.float32)
    out[0::2, :] = low.float()
    out[1::2, :] = high.float()
    out = out[:dim, :]
    s_t = torch.as_tensor(scales, device=device, dtype=torch.float32)
    return out * s_t[None, :]


def bytes_per_column(dim: int, codec: str) -> int:
    """Exact raw uncompressed bytes per stored basis column (including per-column FP16 scale)."""
    if codec == "fp16":
        return 2 * dim
    if codec == "int8":
        return dim + 2  # dim int8 + 1 fp16 scale
    if codec in ("int4_raw", "int4_dct"):
        return ((dim + 1) // 2) + 2  # ceil(dim/2) uint8 + 1 fp16 scale
    raise ValueError(f"Unknown codec: {codec}")


def _pack_int4_signed(q_signed: torch.Tensor, scales_fp16: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Pack signed integer [-7, 7] tensor (dim, m) bit-identically to quantize_pack_int4_columns."""
    dim, cols = int(q_signed.shape[0]), int(q_signed.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return np.zeros((packed_rows, 0), dtype=np.uint8), np.zeros((0,), dtype=np.float16)

    q_u8 = (q_signed.clamp(-7, 7).to(torch.int16) + 8).to(torch.uint8).cpu().numpy()
    if dim % 2 == 1:
        pad = np.full((1, cols), 8, dtype=np.uint8)
        q_u8 = np.concatenate([q_u8, pad], axis=0)
    low = q_u8[0::2, :] & 0x0F
    high = (q_u8[1::2, :] & 0x0F) << 4
    packed = (low | high).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales_fp16.cpu().numpy().astype(np.float16))


# --------------------------------------------------------------------------- GPTQ helpers
def _compute_gptq_upper_inv_factor(h_p: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Compute exact upper-triangular R in float64 satisfying R^T R = H_p^{-1}."""
    dim = int(h_p.shape[0])
    eye = torch.eye(dim, dtype=torch.float64)
    h_sym = 0.5 * (h_p + h_p.T)
    extra_jitter = 0.0
    for jitter in (0.0, 1e-12, 1e-10, 1e-8):
        try:
            cand = h_sym if jitter == 0.0 else (h_sym + jitter * eye)
            l_mat = torch.linalg.cholesky(cand)
            h_inv = torch.cholesky_inverse(l_mat)
            h_inv = 0.5 * (h_inv + h_inv.T)
            r_mat = torch.linalg.cholesky(h_inv, upper=True)
            extra_jitter = jitter
            return r_mat, extra_jitter
        except RuntimeError:
            continue
    raise RuntimeError("Failed to compute float64 Cholesky inverse factor R for GPTQ")


def _build_hessian_in_transform_space(
    cov_f64: torch.Tensor,
    *,
    transform: str,
    gamma: float,
    hessian_mode: str,
    offdiag_lambda: float,
) -> torch.Tensor:
    dim = int(cov_f64.shape[0])
    cov_cpu = 0.5 * (
        cov_f64.to(device=torch.device("cpu"), dtype=torch.float64)
        + cov_f64.to(device=torch.device("cpu"), dtype=torch.float64).T
    )
    if transform in ("left_dct", "dct_2d"):
        c_d = dct2_matrix(dim, dtype=torch.float64)
        h_raw = c_d @ cov_cpu @ c_d.T
    elif transform == "raw":
        h_raw = cov_cpu.clone()
    else:
        raise ValueError(f"Unsupported transform: {transform}")
    h_raw = 0.5 * (h_raw + h_raw.T)

    if gamma > 0.0:
        damp = float(gamma) * float(torch.trace(cov_cpu).item()) / float(dim)
        if damp <= 0.0:
            damp = 1e-12
        h_raw.diagonal().add_(damp)
    else:
        # Ensure strict numerical SPD even at gamma = 0
        h_raw.diagonal().add_(1e-12)

    if hessian_mode == "full":
        return h_raw
    if hessian_mode == "identity":
        return torch.eye(dim, dtype=torch.float64)
    if hessian_mode == "diag":
        return torch.diag(torch.diagonal(h_raw).clamp_min(1e-12))
    if hessian_mode == "interp":
        lam = float(offdiag_lambda)
        if not (0.0 <= lam <= 1.0):
            raise ValueError(f"offdiag_lambda must lie in [0, 1], got {lam}")
        h_diag = torch.diag(torch.diagonal(h_raw).clamp_min(1e-12))
        return h_diag + lam * (h_raw - h_diag)
    raise ValueError(f"Unsupported hessian_mode: {hessian_mode}")


def _choose_s1_clipped_scales(
    v_32: torch.Tensor,
    *,
    weights_d: torch.Tensor | None = None,
    alphas: tuple[float, ...] = S1_ALPHAS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Per-column MSE-optimal (or diag(H)-weighted MSE-optimal) INT4 clipping scales in FP16."""
    dim, cols = int(v_32.shape[0]), int(v_32.shape[1])
    if cols == 0:
        return torch.zeros((0,), dtype=torch.float16), {"mean_alpha": 1.0, "alpha_counts": {}}

    x = v_32.float().cpu()
    max_abs = x.abs().amax(dim=0)  # (cols,)
    w_col = (
        torch.ones((dim, 1), dtype=torch.float64)
        if weights_d is None
        else weights_d.to(device=torch.device("cpu"), dtype=torch.float64).reshape(dim, 1).clamp_min(0.0)
    )
    x64 = x.to(dtype=torch.float64)

    best_err = torch.full((cols,), float("inf"), dtype=torch.float64)
    best_scales_fp16 = torch.ones((cols,), dtype=torch.float16)
    best_alpha = torch.ones((cols,), dtype=torch.float64)

    # Iterate descending so ties keep larger alpha (exact Stage 7 tie-break rule)
    for alpha in sorted((float(a) for a in alphas), reverse=True):
        sc_fp16 = ((alpha * max_abs) / 7.0).clamp_min(1e-7).to(torch.float16)
        sc_eff = sc_fp16.float().clamp_min(1e-7).to(torch.float64)
        q = torch.round(x64 / sc_eff[None, :]).clamp(-7.0, 7.0)
        recon = q * sc_eff[None, :]
        err = (w_col * (x64 - recon).square()).sum(dim=0)
        better = err < best_err
        if better.any():
            best_err = torch.where(better, err, best_err)
            best_scales_fp16 = torch.where(better, sc_fp16, best_scales_fp16)
            best_alpha = torch.where(better, torch.full_like(best_alpha, alpha), best_alpha)

    counts: dict[str, int] = {}
    for a in sorted((float(v) for v in alphas), reverse=True):
        counts[f"{a:.2f}"] = int((best_alpha == a).sum().item())
    return best_scales_fp16, {"mean_alpha": float(best_alpha.mean().item()), "alpha_counts": counts}


# --------------------------------------------------------------------------- INT4 (all variants)
def quantize_int4_columns(
    u_true: torch.Tensor,
    cov_f64: torch.Tensor,
    *,
    transform: str = "left_dct",
    solver: str = "gptq",
    hessian_mode: str = "full",
    offdiag_lambda: float = 1.0,
    gamma: float = S2_GAMMA,
    order_mode: str = "desc",
    use_s1_clip: bool = False,
    s1_diag_weighted: bool = False,
    alphas: tuple[float, ...] = S1_ALPHAS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """INT4-quantize a (D, m) basis: rotation x {RTN, MSE-clip RTN, GPTQ}.

    ``transform``: ``left_dct`` (LDCT), ``dct_2d`` (DCT2D) or ``raw`` (no rotation).
    ``solver='rtn'`` rounds every coefficient independently; ``solver='gptq'``
    quantizes the D rows one at a time (largest Hessian diagonal first) and
    pushes each row's rounding error onto the rows not yet quantized, weighted
    by the inverse Hessian, so the error that matters for scoring
    (x^T dU)^2 = dU^T Sigma dU is minimised instead of ||dU||^2.
    ``use_s1_clip`` picks the per-column scale from :data:`S1_ALPHAS` by MSE.

    Returns (packed codes uint8 (ceil(D/2), m), FP16 scales (m,), diagnostics).
    Verbatim copy of ``quantize_s2_gptq_generalized`` (Stage 8).
    """
    if transform not in ("left_dct", "raw", "dct_2d"):
        raise ValueError(f"Unsupported transform: {transform}")
    if solver not in ("gptq", "rtn"):
        raise ValueError(f"Unsupported solver: {solver}")
    if order_mode not in ("desc", "natural", "asc"):
        raise ValueError(f"Unsupported order_mode: {order_mode}")

    dim, cols = int(u_true.shape[0]), int(u_true.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return (
            np.zeros((packed_rows, 0), dtype=np.uint8),
            np.zeros((0,), dtype=np.float16),
            {
                "transform": transform,
                "solver": solver,
                "hessian_mode": hessian_mode,
                "offdiag_lambda": float(offdiag_lambda),
                "gamma": float(gamma),
                "order_mode": order_mode,
                "overflow_rate": 0.0,
                "boundary_rate": 0.0,
                "extra_jitter": 0.0,
                "r_diag_min": 1.0,
            },
        )

    u_cpu_32 = u_true.float().cpu()
    u_cpu_64 = u_true.to(device=torch.device("cpu"), dtype=torch.float64)

    if transform == "left_dct":
        v_32 = dct2_matrix(dim, dtype=torch.float32) @ u_cpu_32
        v_64 = dct2_matrix(dim, dtype=torch.float64) @ u_cpu_64
    elif transform == "dct_2d":
        v_32 = (dct2_matrix(dim, dtype=torch.float32) @ u_cpu_32) @ dct2_matrix(cols, dtype=torch.float32).T
        v_64 = (dct2_matrix(dim, dtype=torch.float64) @ u_cpu_64) @ dct2_matrix(cols, dtype=torch.float64).T
    else:  # raw
        v_32 = u_cpu_32
        v_64 = u_cpu_64

    h_mat = _build_hessian_in_transform_space(
        cov_f64,
        transform=transform,
        gamma=gamma,
        hessian_mode=hessian_mode,
        offdiag_lambda=offdiag_lambda,
    )

    clip_diag: dict[str, Any] = {"mean_alpha": 1.0}
    if use_s1_clip:
        w_d = torch.diagonal(h_mat) if s1_diag_weighted else None
        scales_fp16, clip_diag = _choose_s1_clipped_scales(v_32, weights_d=w_d, alphas=alphas)
    else:
        scales_fp16 = (v_32.abs().amax(dim=0) / 7.0).clamp_min(1e-7).to(torch.float16)
    s_eff = scales_fp16.float().clamp_min(1e-7).to(torch.float64)

    total_elems = dim * cols
    if solver == "rtn":
        overflow_count = int((v_64.abs() > 7.0 * s_eff[None, :]).sum().item())
        q_nat = torch.round(v_64 / s_eff[None, :]).clamp(-7.0, 7.0).to(torch.int16)
        boundary_count = int((q_nat.abs() == 7).sum().item())
        packed, sc_np = _pack_int4_signed(q_nat, scales_fp16)
        return packed, sc_np, {
            "transform": transform,
            "solver": solver,
            "hessian_mode": hessian_mode,
            "offdiag_lambda": float(offdiag_lambda),
            "gamma": float(gamma),
            "order_mode": order_mode,
            "overflow_rate": float(overflow_count) / float(max(total_elems, 1)),
            "boundary_rate": float(boundary_count) / float(max(total_elems, 1)),
            "extra_jitter": 0.0,
            "r_diag_min": 1.0,
            "mean_alpha": float(clip_diag.get("mean_alpha", 1.0)),
        }

    # Determine permutation order
    diag_h = torch.diagonal(h_mat).tolist()
    if order_mode == "desc":
        perm_list = sorted(range(dim), key=lambda i: (-float(diag_h[i]), i))
    elif order_mode == "asc":
        perm_list = sorted(range(dim), key=lambda i: (float(diag_h[i]), i))
    else:  # natural
        perm_list = list(range(dim))
    perm = torch.tensor(perm_list, dtype=torch.long)

    h_p = h_mat[perm][:, perm]
    w_p = v_64[perm, :].clone()
    r_mat, extra_jitter = _compute_gptq_upper_inv_factor(h_p)

    q_p = torch.empty((dim, cols), dtype=torch.int16)
    overflow_count = 0
    boundary_count = 0
    for i in range(dim):
        w_i = w_p[i, :]
        overflow_count += int((w_i.abs() > 7.0 * s_eff).sum().item())
        q_i = torch.round(w_i / s_eff).clamp(-7.0, 7.0)
        boundary_count += int((q_i.abs() == 7.0).sum().item())
        q_p[i, :] = q_i.to(torch.int16)
        w_hat_i = q_i * s_eff
        err_i = (w_i - w_hat_i) / r_mat[i, i]
        if i + 1 < dim:
            w_p[i + 1 :, :] -= r_mat[i, i + 1 :].unsqueeze(1) * err_i.unsqueeze(0)

    q_nat = torch.empty_like(q_p)
    q_nat[perm, :] = q_p
    packed, sc_np = _pack_int4_signed(q_nat, scales_fp16)
    return packed, sc_np, {
        "transform": transform,
        "solver": solver,
        "hessian_mode": hessian_mode,
        "offdiag_lambda": float(offdiag_lambda),
        "gamma": float(gamma),
        "order_mode": order_mode,
        "overflow_rate": float(overflow_count) / float(max(total_elems, 1)),
        "boundary_rate": float(boundary_count) / float(max(total_elems, 1)),
        "extra_jitter": float(extra_jitter),
        "r_diag_min": float(torch.diagonal(r_mat).abs().min().item()),
        "mean_alpha": float(clip_diag.get("mean_alpha", 1.0)),
    }
