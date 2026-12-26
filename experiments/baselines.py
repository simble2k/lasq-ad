"""Covariance-exact same-feature baselines for the 100%-train full-frame ablation suite.

Implements:
  - ``RP-PCA-Tight-FP16`` (Stage 8C exact binary-search synchronized projection dimension
    under raw container budget, using exact ``P^T Sigma P`` covariance projection)
  - ``Mahalanobis-LW`` (regularized full-covariance Gaussian ceiling)
  - ``DiagGauss-LW`` (diagonal Gaussian floor, ~6 KiB)
  - ``MeanOnly`` (mean-distance floor, ~3 KiB)

All baselines consume only the already-computed float64 ``(mu, cov)`` per scale,
requiring zero extra backbone passes and zero build-token RAM.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
import struct
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from lasq_ad.scoring import gaussian_blur_separable, mtop1p_score

MAGIC_RP_PCA = b"S8RP"
RP_PCA_SEED = 20308


def _serialize_s8_container(magic: bytes, header: dict[str, Any], ordered_arrays: list[np.ndarray]) -> bytes:
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    chunks = [magic, struct.pack("<I", len(header_bytes)), header_bytes]
    for arr in ordered_arrays:
        chunks.append(np.ascontiguousarray(arr).tobytes())
    return b"".join(chunks)


def _rp_orthogonal_matrix_f64(dim: int, d_rp: int, seed: int, device: torch.device) -> torch.Tensor:
    """Exact Stage 8C orthonormal random projection matrix P of shape (dim, d_rp) in float64."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    g = torch.randn((dim, d_rp), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g, mode="reduced")
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1.0
    q = q * signs[None, :]
    return q.to(device=device, dtype=torch.float64)


def _fit_rp_pca_from_cov(
    mus_f64: list[torch.Tensor],
    covs_f64: list[torch.Tensor],
    cur_drps: list[int],
    *,
    ev_threshold: float,
    scale_weights: tuple[float, ...],
    seed: int,
    device: torch.device,
) -> tuple[bytes, dict[str, Any], list[dict[str, Any]]]:
    """Fit exact RP-PCA in R^{d_rp} from (mu_x, cov_x) via mu_y = P^T mu_x, cov_y = P^T cov_x P."""
    scale_metas: list[dict[str, Any]] = []
    ordered_arrs: list[np.ndarray] = []
    heads: list[dict[str, Any]] = []

    for s_idx, (mu_x, cov_x, d_rp) in enumerate(zip(mus_f64, covs_f64, cur_drps, strict=True)):
        dim = int(mu_x.shape[0])
        rp_seed = int(seed + 997 * s_idx)
        p_mat = _rp_orthogonal_matrix_f64(dim, d_rp, rp_seed, device)
        mu_y = p_mat.T @ mu_x
        cov_y = p_mat.T @ cov_x @ p_mat
        cov_y = 0.5 * (cov_y + cov_y.T)

        evals, evecs = torch.linalg.eigh(cov_y)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp_min(0.0)
        evecs = evecs[:, order]

        tot = float(evals.sum().item())
        if tot <= 0.0:
            k_top = 1
        else:
            csum = torch.cumsum(evals, dim=0) / tot
            idx = torch.nonzero(csum >= ev_threshold, as_tuple=False)
            k_top = int(idx[0].item()) + 1 if idx.numel() > 0 else d_rp
        k_top = max(1, min(d_rp, k_top))
        k_minor = d_rp - k_top
        side = "minor" if k_minor < k_top else "top"
        m_cols = k_top if side == "top" else k_minor
        u_sel = evecs[:, :m_cols] if side == "top" else evecs[:, d_rp - m_cols :]

        mu_fp16 = np.ascontiguousarray(mu_y.float().cpu().numpy().astype(np.float16))
        basis_fp16 = np.ascontiguousarray(u_sel.float().cpu().numpy().astype(np.float16))
        arrs = {"basis": basis_fp16, "mu": mu_fp16}
        sm = {
            "dim": dim,
            "d_rp": int(d_rp),
            "rp_seed": rp_seed,
            "side": side,
            "m": int(m_cols),
            "k_top": int(k_top),
            "arrays": {
                k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
                for k, a in arrs.items()
            },
        }
        scale_metas.append(sm)
        for k in sorted(arrs.keys()):
            ordered_arrs.append(arrs[k])

        u_hat = torch.as_tensor(basis_fp16, device=device, dtype=torch.float32)
        q_mat = torch.linalg.qr(u_hat, mode="reduced")[0] if u_hat.shape[1] > 0 else u_hat
        heads.append({
            "P": p_mat.float(),
            "mu": torch.as_tensor(mu_fp16, device=device, dtype=torch.float32),
            "Q": q_mat,
            "side": side,
            "dim": dim,
            "d_rp": int(d_rp),
            "m": int(m_cols),
        })

    header = {"v": 1, "kind": "rp_pca_fp16", "sw": list(scale_weights), "scales": scale_metas}
    payload = _serialize_s8_container(MAGIC_RP_PCA, header, ordered_arrs)
    return payload, header, heads


def encode_and_load_rp_pca_tight(
    mus_f64: list[torch.Tensor],
    covs_f64: list[torch.Tensor],
    *,
    budget_kib: float,
    device: torch.device,
    ev_threshold: float = 0.99,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    seed: int = RP_PCA_SEED,
    local_refine_window: int = 16,
) -> dict[str, Any]:
    """Stage 8C RP-PCA-Tight-FP16: binary-search largest synchronized d_rp under budget_kib."""
    t0 = perf_counter()
    budget_bytes = int(round(float(budget_kib) * 1024))
    mus_dev = [m.to(device=device, dtype=torch.float64) for m in mus_f64]
    covs_dev = [c.to(device=device, dtype=torch.float64) for c in covs_f64]
    dims = [int(m.shape[0]) for m in mus_dev]
    max_drp = min(dims)
    min_drp = min(16, max_drp)

    size_cache: dict[int, int] = {}

    def _est_size(drp: int) -> int:
        if drp not in size_cache:
            payload, _, _ = _fit_rp_pca_from_cov(
                mus_dev, covs_dev, [drp] * len(dims),
                ev_threshold=ev_threshold, scale_weights=scale_weights, seed=seed, device=device,
            )
            size_cache[drp] = len(payload)
        return size_cache[drp]

    lo, hi = min_drp, max_drp
    best_drp = min_drp
    if _est_size(hi) <= budget_bytes:
        best_drp = hi
    else:
        while lo <= hi:
            mid = (lo + hi) // 2
            if _est_size(mid) <= budget_bytes:
                best_drp = mid
                lo = mid + 1
            else:
                hi = mid - 1
        upper_probe = min(max_drp, best_drp + int(local_refine_window))
        for cand in range(best_drp + 1, upper_probe + 1):
            if _est_size(cand) <= budget_bytes:
                best_drp = cand

    payload, header, heads = _fit_rp_pca_from_cov(
        mus_dev, covs_dev, [best_drp] * len(dims),
        ev_threshold=ev_threshold, scale_weights=scale_weights, seed=seed, device=device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "payload": payload,
        "header": header,
        "heads": heads,
        "raw_bytes": len(payload),
        "payload_sha256": sha256(payload).hexdigest(),
        "d_rp_per_scale": [best_drp] * len(dims),
        "cols_per_scale": [int(h["m"]) for h in heads],
        "sides_per_scale": [str(h["side"]) for h in heads],
        "load_ms": (perf_counter() - t0) * 1000.0,
    }


@torch.no_grad()
def score_rp_pca_bank(
    tokens_per_scale: list[torch.Tensor],
    loaded: dict[str, Any],
    device: torch.device,
    *,
    out_size: tuple[int, int] = (256, 256),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded["heads"]
    weights = loaded["header"].get("sw", [0.4, 0.6] if len(heads) == 2 else [1.0 / len(heads)] * len(heads))
    fused = None
    for tok, head, w in zip(tokens_per_scale, heads, weights, strict=True):
        n_imgs, n_patches, dim = tok.shape
        side_p = int(round(math.sqrt(n_patches)))
        p_mat = head["P"]
        mu = head["mu"]
        q_mat = head["Q"]
        side = head["side"]
        m = head["m"]
        chunks = []
        for st in range(0, n_imgs, batch_size):
            x = tok[st : st + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            z = (x @ p_mat) - mu
            if side == "top":
                if m == 0:
                    err = z.square().sum(dim=-1)
                else:
                    proj = z @ q_mat
                    err = (z - proj @ q_mat.T).square().sum(dim=-1)
            else:
                if m == 0:
                    err = torch.zeros(z.shape[0], device=device, dtype=torch.float32)
                else:
                    err = (z @ q_mat).square().sum(dim=-1)
            chunks.append(err.reshape(-1, side_p, side_p))
        raw_map = torch.cat(chunks, dim=0)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)
    scores = mtop1p_score(fused, frac=0.01)
    return scores, fused


@torch.no_grad()
def score_gaussian_baseline(
    tokens_per_scale: list[torch.Tensor],
    mus_f64: list[torch.Tensor],
    covs_f64: list[torch.Tensor],
    *,
    kind: str,
    device: torch.device,
    out_size: tuple[int, int] = (256, 256),
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    shrinkage: float = 0.05,
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Evaluate covariance-based Gaussian ceilings/floors: ``mean_only``, ``diag_gauss``, ``mahalanobis``."""
    fused = None
    raw_bytes = 64  # small container header estimate
    for tok, mu_64, cov_64, w in zip(tokens_per_scale, mus_f64, covs_f64, scale_weights, strict=True):
        n_imgs, n_patches, dim = tok.shape
        side_p = int(round(math.sqrt(n_patches)))
        mu_fp16 = mu_64.float().to(torch.float16).float().to(device)
        cov_d = 0.5 * (cov_64.to(device=device, dtype=torch.float64) + cov_64.to(device=device, dtype=torch.float64).T)
        tr_avg = float(torch.trace(cov_d).item()) / float(dim)

        if kind == "mean_only":
            raw_bytes += 2 * dim
            inv_var = None
            prec_chol = None
        elif kind == "diag_gauss":
            raw_bytes += 4 * dim  # mu FP16 + var FP16
            var = (1.0 - shrinkage) * torch.diagonal(cov_d).clamp_min(0.0) + shrinkage * max(tr_avg, 1e-6)
            inv_var = (1.0 / var.float().to(torch.float16).float().clamp_min(1e-6)).to(device)
            prec_chol = None
        elif kind == "mahalanobis":
            # Upper-triangular FP16 precision + FP16 mu
            raw_bytes += 2 * dim + 2 * (dim * (dim + 1) // 2)
            eye = torch.eye(dim, device=device, dtype=torch.float64)
            cov_reg = (1.0 - shrinkage) * cov_d + shrinkage * max(tr_avg, 1e-6) * eye
            l_mat = torch.linalg.cholesky(cov_reg)
            prec = torch.cholesky_inverse(l_mat)
            prec = 0.5 * (prec + prec.T)
            prec_chol = torch.linalg.cholesky(prec).float()
            inv_var = None
        else:
            raise ValueError(f"Unknown Gaussian baseline kind: {kind!r}")

        chunks = []
        for st in range(0, n_imgs, batch_size):
            x = tok[st : st + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            z = x - mu_fp16
            if kind == "mean_only":
                err = z.square().sum(dim=-1)
            elif kind == "diag_gauss":
                err = (z.square() * inv_var[None, :]).sum(dim=-1)
            else:
                err = (z @ prec_chol).square().sum(dim=-1)
            chunks.append(err.reshape(-1, side_p, side_p))
        raw_map = torch.cat(chunks, dim=0)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)

    scores = mtop1p_score(fused, frac=0.01)
    return scores, fused, raw_bytes


def encode_int4_weighted_byte_split(
    spectra: list[Any],
    covs_f64: list[torch.Tensor],
    *,
    budget_kib: float,
    split_weights: tuple[float, ...] = (0.4, 0.6),
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    side_mode: str = "adaptive",
) -> dict[str, Any]:
    """Encode Comp-LDCT-GPTQ4 splitting remaining bytes by ``split_weights`` (e.g. 0.4/0.6 Stage 6 ablation)."""
    from lasq_ad.bank import SubspaceCodecConfig, _estimate_fixed_overhead_bytes, serialize_class_bank
    from lasq_ad.pca import select_basis
    from lasq_ad.quantizers import bytes_per_column, quantize_int4_columns

    budget_bytes = int(round(float(budget_kib) * 1024))
    cfg = SubspaceCodecConfig(
        side_mode=side_mode, codec="int4_dct", minor_strategy="contiguous",
        use_qr=True, budget_bytes=budget_bytes, allocation_mode="equal",
        scale_weights=scale_weights,
    )
    overhead = _estimate_fixed_overhead_bytes(spectra, cfg)
    remaining = max(0, budget_bytes - overhead)
    w_sum = sum(split_weights)
    norm_w = [w / w_sum for w in split_weights]
    full_ranks = [
        sp.k_top if (side_mode == "top" or (side_mode == "adaptive" and sp.adaptive_side == "top")) else sp.k_minor
        for sp in spectra
    ]
    caps = [
        min(fr, max(0, int(math.floor(remaining * w)) // bytes_per_column(sp.dim, "int4_dct")))
        for sp, w, fr in zip(spectra, norm_w, full_ranks, strict=True)
    ]

    def _pack(cur_caps: list[int]) -> tuple[bytes, dict[str, Any], list[torch.Tensor]]:
        scale_metas, ordered_arrs, true_bases = [], [], []
        for s_idx, (sp, cap) in enumerate(zip(spectra, cur_caps, strict=True)):
            chosen_side, u_true, full_m = select_basis(sp, side_mode, max_cols=cap, minor_strategy="contiguous")
            dim, m = int(u_true.shape[0]), int(u_true.shape[1])
            mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
            packed, sc_np, _ = quantize_int4_columns(u_true, covs_f64[s_idx], transform="left_dct", solver="gptq")
            arrs = {"mu": mu_fp16, "basis": packed, "scales": sc_np}
            sm = {
                "dim": dim, "m": m, "full_m": full_m, "k_top": sp.k_top,
                "side": chosen_side, "codec": "int4_dct",
                "arrays": {k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)} for k, a in arrs.items()},
            }
            scale_metas.append(sm)
            true_bases.append(u_true)
            for k in sorted(arrs.keys()):
                ordered_arrs.append(arrs[k])
        header = {
            "v": 1, "side_mode": side_mode, "codec": "int4_dct", "use_qr": True,
            "minor_strategy": "contiguous", "alloc": "weighted_split", "sw": list(scale_weights),
            "scales": scale_metas, "extra_arrays": {},
        }
        return serialize_class_bank(header, ordered_arrs), header, true_bases

    payload, header, true_bases = _pack(caps)
    cur_caps = list(caps)
    while len(payload) > budget_bytes and any(c > 0 for c in cur_caps):
        idx = int(np.argmax(cur_caps))
        cur_caps[idx] -= 1
        payload, header, true_bases = _pack(cur_caps)

    return {
        "payload": payload,
        "header": header,
        "true_bases": true_bases,
        "raw_bytes": len(payload),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "sides_per_scale": [str(sm["side"]) for sm in header["scales"]],
        "payload_sha256": sha256(payload).hexdigest(),
    }
