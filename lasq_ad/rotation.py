"""Orthonormal rotations applied to a basis before quantization.

Source: sc203_bplus/subspace_codec.py (dct2_matrix, copied verbatim).

Why rotate?  Eigenvector columns often have a few very large entries. A
per-column INT4 scale is set by the largest entry, so the remaining entries
collapse to 0. Multiplying by an orthonormal matrix C_D *from the left*
(along the feature axis D) spreads that energy evenly (peak/L2 drops from
~0.955 to ~0.165 on DINOv2 complements) without changing the subspace the
decoder recovers, because the decoder multiplies by C_D^T again.

A rotation *from the right* (C_m, mixing columns) is free at decode time:
span(U C_m^T) = span(U), and the load-time QR only depends on the span. That
is why ``DCT2D`` (left + right) and ``LDCT`` (left only) share one decoder.
"""

from __future__ import annotations

import math

import torch


def dct2_matrix(n: int, *, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact orthonormal DCT-II matrix C of shape (n, n) satisfying C^T C = C C^T = I_n."""
    if n <= 0:
        return torch.empty((0, 0), device=device, dtype=dtype)
    k = torch.arange(n, device=device, dtype=torch.float64)[:, None]
    j = torch.arange(n, device=device, dtype=torch.float64)[None, :]
    mat = torch.cos(math.pi * (2.0 * j + 1.0) * k / (2.0 * n))
    mat[0] *= math.sqrt(1.0 / n)
    if n > 1:
        mat[1:] *= math.sqrt(2.0 / n)
    return mat.to(dtype=dtype)


def left_dct(u: torch.Tensor) -> torch.Tensor:
    """LDCT: rotate a (D, m) basis along the feature axis, V = C_D U."""
    return dct2_matrix(int(u.shape[0]), dtype=u.dtype) @ u


def dct_2d(u: torch.Tensor) -> torch.Tensor:
    """DCT2D: V = C_D U C_m^T (the right factor does not change the span)."""
    d, m = int(u.shape[0]), int(u.shape[1])
    return (dct2_matrix(d, dtype=u.dtype) @ u) @ dct2_matrix(m, dtype=u.dtype).T


def peak_to_l2(v: torch.Tensor) -> torch.Tensor:
    """Per-column max|v| / ||v||_2: the outlier measure the rotation reduces."""
    return v.abs().amax(dim=0) / v.norm(dim=0).clamp_min(1e-12)
