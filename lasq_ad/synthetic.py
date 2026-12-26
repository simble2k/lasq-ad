"""Deterministic synthetic patch features with a DINOv2-like spectrum.

Used by the CPU demo, the parity fixtures and the tests. Eigenvalues decay as
exp(-i / s); ``s`` is chosen so the tau = 0.99 PCA subspace keeps ~78 % of the
dimensions and the complement ~22 %, as for DINOv2-B/14 (about 600 / 168 of 768).
A sparse random rotation gives the eigenvectors a few large entries, the kind of
outliers that make plain INT4 rounding fail.
"""

from __future__ import annotations

import numpy as np
import torch


def _rotation(dim: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    q = q * np.sign(np.diag(r))[None, :]
    # Mix in a few axis-aligned spikes so some eigenvector entries are large.
    spikes = np.eye(dim)[:, rng.permutation(dim)]
    q2, r2 = np.linalg.qr(0.35 * q + spikes)
    return q2 * np.sign(np.diag(r2))[None, :]


def make_maps(n_images: int = 10, size: int = 32, seed: int = 0) -> dict[str, np.ndarray]:
    """Synthetic ground-truth masks and two competing anomaly maps (for metric tests).

    Half of the images are defective with 1-2 rectangular regions of varied size;
    map ``a`` separates defects better than map ``b``.
    """
    rng = np.random.default_rng(seed)
    masks = np.zeros((n_images, size, size), dtype=bool)
    labels = np.zeros(n_images, dtype=np.int64)
    for i in range(n_images // 2, n_images):
        labels[i] = 1
        for _ in range(int(rng.integers(1, 3))):
            h, w = (int(v) for v in rng.integers(2, size // 3, size=2))
            y, x = int(rng.integers(0, size - h)), int(rng.integers(0, size - w))
            masks[i, y : y + h, x : x + w] = True
    noise = rng.standard_normal((2, n_images, size, size)).astype(np.float32)
    maps_a = (noise[0] + 2.0 * masks).astype(np.float32)
    maps_b = (noise[1] + 1.0 * masks).astype(np.float32)
    return {"masks": masks, "labels": labels, "maps_a": maps_a, "maps_b": maps_b}


def make_tokens(
    dim: int = 64,
    *,
    n_images: int = 40,
    grids: tuple[int, ...] = (4, 8),
    seed: int = 0,
    decay: float | None = None,
    anomaly_strength: float = 0.0,
    structure_seed: int = 0,
) -> list[torch.Tensor]:
    """Return one float32 tensor (n_images, grid*grid, dim) per scale.

    The covariance structure (rotation, mean) depends only on ``structure_seed``,
    so build and test sets drawn with different ``seed`` share one distribution.
    With ``anomaly_strength > 0`` a 2x2 patch block of every image is pushed along
    low-variance directions (a synthetic defect: invisible to the PCA side,
    obvious to the complement).
    """
    srng = np.random.default_rng(structure_seed)
    s = decay if decay is not None else dim / 4.6 * 0.78
    evals = np.exp(-np.arange(dim) / s)
    rot = _rotation(dim, srng)
    mean = srng.standard_normal(dim) * 0.1
    defect_dir = rot[:, -dim // 8:].sum(axis=1)
    defect_dir /= np.linalg.norm(defect_dir)
    rng = np.random.default_rng(seed)
    out = []
    for g in grids:
        z = rng.standard_normal((n_images, g * g, dim)) * np.sqrt(evals)[None, None, :]
        x = z @ rot.T + mean[None, None, :]
        if anomaly_strength > 0.0:
            idx = np.arange(g * g).reshape(g, g)[:2, :2].ravel()
            x[:, idx, :] += anomaly_strength * float(np.sqrt(evals[0])) * defect_dir[None, None, :]
        out.append(torch.from_numpy(x.astype(np.float32)))
    return out
