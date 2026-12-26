"""Anomaly maps and image scores from a loaded bank.

Source: sc203_bplus/subspace_codec.py (gaussian_blur_separable, mtop1p_score,
score_single_scale_tokens, score_multiscale_bank), copied verbatim.

Per scale and per patch token x:
  * Comp bank (stores the complement Q):  score = ||Q^T (x - mu)||^2
  * PCA bank  (stores the principal Q):    score = ||(x - mu) - Q Q^T (x - mu)||^2
Both are the squared distance of x to the normal PCA subspace, so a full-rank
Comp bank and a full-rank PCA bank give the same detector; the complement
simply needs 3-4x fewer columns on DINOv2 (~168 vs ~600 of 768).

Maps of the two scales (392 and 784 input) are upsampled to 224x224, blurred
(Gaussian k=3, sigma=4) and fused 0.4 * M_392 + 0.6 * M_784. The image score is
the mean of the top 1 % pixels.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def gaussian_blur_separable(maps: torch.Tensor, k_size: int = 3, sigma: float = 4.0) -> torch.Tensor:
    """Exact 2D separable Gaussian blur on GPU/CPU (matching SubspaceAD k=3, sigma=4.0)."""
    if sigma <= 0.0 or k_size <= 1:
        return maps
    radius = k_size // 2
    coords = torch.arange(-radius, radius + 1, device=maps.device, dtype=torch.float64)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = (k1 / k1.sum()).float()
    x = maps if maps.ndim == 4 else maps.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k1.view(1, 1, -1, 1))
    return x if maps.ndim == 4 else x.squeeze(1)


def box_blur_separable(maps: torch.Tensor, k_size: int = 3) -> torch.Tensor:
    """Exact 2D separable box blur matching Stage 8 micro-controls (replicate padding)."""
    if k_size <= 1:
        return maps
    radius = k_size // 2
    x = maps if maps.ndim == 4 else maps.unsqueeze(1)
    k1 = torch.full((k_size,), 1.0 / float(k_size), device=x.device, dtype=torch.float32)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k1.view(1, 1, -1, 1))
    return x if maps.ndim == 4 else x.squeeze(1)


def apply_blur(maps: torch.Tensor, blur_mode: str) -> torch.Tensor:
    """Apply one of the Stage 8 micro-control blur modes: none, box3, gaussian_k3_s4, gaussian_k25_s4."""
    if blur_mode == "none":
        return maps
    if blur_mode == "gaussian_k3_s4":
        return gaussian_blur_separable(maps, k_size=3, sigma=4.0)
    if blur_mode == "gaussian_k25_s4":
        return gaussian_blur_separable(maps, k_size=25, sigma=4.0)
    if blur_mode == "box3":
        return box_blur_separable(maps, k_size=3)
    raise ValueError(f"Unknown blur_mode: {blur_mode!r}")


def mtop1p_score(maps: torch.Tensor, frac: float = 0.01) -> torch.Tensor:
    flat = maps.flatten(1)
    k = max(1, int(round(flat.shape[1] * frac)))
    return flat.topk(k, dim=1).values.mean(dim=1)


def score_single_scale_tokens(
    tokens: torch.Tensor,
    head: dict,
    device: torch.device,
    *,
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute exact per-patch squared residual map (N, H_p, W_p) with no catastrophic cancellation."""
    n_imgs, n_patches, dim = tokens.shape
    side_p = int(round(math.sqrt(n_patches)))
    if side_p * side_p != n_patches:
        raise ValueError(f"Non-square patch grid: {n_patches}")

    mu = head["mu"]
    q_mat = head["Q"]
    side = head["side"]
    m = head["m"]

    out_chunks = []
    for start in range(0, n_imgs, batch_size):
        x = tokens[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
        z = x - mu
        if side == "top":
            if m == 0:
                err = z.square().sum(dim=-1)
            else:
                # Explicit residual ||z - (z Q) Q^T||^2 avoids catastrophic cancellation
                proj = z @ q_mat
                resid = z - (proj @ q_mat.T)
                err = resid.square().sum(dim=-1)
        elif side == "minor":
            if m == 0:
                err = torch.zeros(z.shape[0], device=device, dtype=torch.float32)
            else:
                proj = z @ q_mat
                err = proj.square().sum(dim=-1)
        else:
            raise ValueError(f"Unknown side: {side}")
        out_chunks.append(err.reshape(-1, side_p, side_p))
    return torch.cat(out_chunks, dim=0)


def score_multiscale_bank(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    blur_mode: str | None = None,
    scale_weights: tuple[float, ...] | list[float] | None = None,
    mtop_frac: float = 0.01,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score multi-scale tokens with loaded bank and return (image_scores, anomaly_maps)."""
    heads = loaded_bank["heads"]
    if scale_weights is not None:
        weights = list(scale_weights)
    else:
        weights = loaded_bank["header"].get("sw", [0.4, 0.6] if len(heads) == 2 else [1.0 / len(heads)] * len(heads))
    if len(heads) != len(tokens_per_scale):
        raise ValueError("Mismatch between bank scales and supplied tokens")

    fused = None
    for tok, head, w in zip(tokens_per_scale, heads, weights, strict=True):
        raw_map = score_single_scale_tokens(tok, head, device, batch_size=batch_size)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_mode is not None:
            up = apply_blur(up, blur_mode)
        elif blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)

    scores = mtop1p_score(fused, frac=mtop_frac)
    return scores, fused


def score_images(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: str | torch.device = "cpu",
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper: (image_scores (N,), anomaly_maps (N, 224, 224))."""
    return score_multiscale_bank(tokens_per_scale, loaded_bank, torch.device(device), **kwargs)
