"""Simple, training-free Local & Shared Subspace AD engine (4/3/2-bit LDCT-GPTQ + QR).

Designed around 1st-year linear algebra with 3 clean model families:
  1. Global (K=1): single PCA / complement subspace per scale.
  2. Shared-K / Shared-W: pooled within-cluster covariance
       Sigma_within = sum_c (n_c / N) * Sigma_c
     yielding ONE shared 4/3/2-bit basis Q plus K projected centroids
     mu_tilde_c = Q^T mu_c (and optional normalized per-cluster inverse-variance
     weights w_{c,j} for Shared-W).
  3. Local-K: K separate clusters (K in {4, 8, 16, 32}), each with its own
     4/3/2-bit LDCT-GPTQ + QR basis Q_c, projected mean mu_tilde_c = Q_c^T mu_c
     for complement clusters, `min` or `soft` (scale-invariant softmin)
     combination, and `safe_adaptive` PCA vs complement selection.

All functions run on CPU or CUDA with exact bit-level packing round-trip
verification and strict byte-budget accounting.
"""

from __future__ import annotations

import math
import struct
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from lasq_ad.scoring import gaussian_blur_separable, mtop1p_score

SIMPLE_BANK_HEADER_BYTES = 256
GPTQ_GAMMA = 0.01
DEFAULT_SHRINK_N0 = 256.0
DEFAULT_MIN_CLUSTER_SIZE = 32
DEFAULT_KMEANS_SAMPLES = 150_000
DEFAULT_KMEANS_ITERS = 20


# ==============================================================================
# 1. DCT-II Transform & Exact 4/3/2-Bit Packing
# ==============================================================================
def dct2_matrix_f64(d: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Exact orthonormal D x D DCT-II matrix in float64."""
    a = torch.arange(d, dtype=torch.float64, device=device)[:, None]
    j = torch.arange(d, dtype=torch.float64, device=device)[None, :]
    t = torch.cos(math.pi * (2.0 * j + 1.0) * a / (2.0 * d))
    scale = torch.full((d, 1), math.sqrt(2.0 / d), dtype=torch.float64, device=device)
    scale[0, 0] = math.sqrt(1.0 / d)
    return scale * t


def bytes_per_col(dim: int, bits: int) -> int:
    """Exact serialized bytes per basis column: packed codes + 1 FP16 scale."""
    if bits == 32:
        return int(dim) * 4
    if bits not in (4, 3, 2):
        raise ValueError(f"Unsupported bits={bits}; expected 4, 3, 2, or 32")
    return (int(dim) * int(bits) + 7) // 8 + 2


def pack_unsigned_nbits(u_codes: np.ndarray, bits: int) -> bytes:
    """Bit-pack unsigned integer codes of shape (..., D, m) into contiguous bytes."""
    arr = np.ascontiguousarray(u_codes, dtype=np.uint8)
    if arr.ndim == 2:
        arr_3d = arr[None, :, :]
    elif arr.ndim == 3:
        arr_3d = arr
    else:
        raise ValueError(f"Expected 2D or 3D u_codes, got {arr.shape}")

    k, d, m = arr_3d.shape
    if m == 0:
        return b""
    cols = np.ascontiguousarray(arr_3d.transpose(0, 2, 1)).reshape(k * m, d)

    if bits == 4:
        if d % 2 == 1:
            cols = np.pad(cols, ((0, 0), (0, 1)), mode="constant")
        packed = ((cols[:, 0::2] & 0x0F) | ((cols[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
        return packed.tobytes()

    if bits == 2:
        pad = (-d) % 4
        if pad:
            cols = np.pad(cols, ((0, 0), (0, pad)), mode="constant")
        packed = (
            (cols[:, 0::4] & 0x03)
            | ((cols[:, 1::4] & 0x03) << 2)
            | ((cols[:, 2::4] & 0x03) << 4)
            | ((cols[:, 3::4] & 0x03) << 6)
        ).astype(np.uint8)
        return packed.tobytes()

    if bits == 3:
        n_rows = cols.shape[0]
        b_per_row = (d * 3 + 7) // 8
        pad = (-d) % 8
        c_pad = np.pad(cols, ((0, 0), (0, pad)), mode="constant") if pad else cols
        g = c_pad.reshape(n_rows, -1, 8).astype(np.uint32)
        v = (
            (g[:, :, 0] & 7)
            | ((g[:, :, 1] & 7) << 3)
            | ((g[:, :, 2] & 7) << 6)
            | ((g[:, :, 3] & 7) << 9)
            | ((g[:, :, 4] & 7) << 12)
            | ((g[:, :, 5] & 7) << 15)
            | ((g[:, :, 6] & 7) << 18)
            | ((g[:, :, 7] & 7) << 21)
        )
        out = np.empty((n_rows, g.shape[1] * 3), dtype=np.uint8)
        out[:, 0::3] = (v & 0xFF).astype(np.uint8)
        out[:, 1::3] = ((v >> 8) & 0xFF).astype(np.uint8)
        out[:, 2::3] = ((v >> 16) & 0xFF).astype(np.uint8)
        return np.ascontiguousarray(out[:, :b_per_row]).tobytes()

    raise ValueError(f"Unsupported bits={bits}")


def unpack_unsigned_nbits(buf: bytes, k: int, dim: int, m: int, bits: int) -> np.ndarray:
    """Exact inverse of pack_unsigned_nbits -> uint8 array of shape (K, D, m)."""
    if m == 0:
        return np.empty((k, dim, 0), dtype=np.uint8)
    n_rows = k * m
    b_per_row = (dim * bits + 7) // 8
    raw = np.frombuffer(buf, dtype=np.uint8)
    expected = n_rows * b_per_row
    if raw.size != expected:
        raise ValueError(f"Packed buffer mismatch: got {raw.size} B, expected {expected} B")
    mat = raw.reshape(n_rows, b_per_row)

    if bits == 4:
        out = np.empty((n_rows, b_per_row * 2), dtype=np.uint8)
        out[:, 0::2] = mat & 0x0F
        out[:, 1::2] = (mat >> 4) & 0x0F
        cols = out[:, :dim]
    elif bits == 2:
        out = np.empty((n_rows, b_per_row * 4), dtype=np.uint8)
        out[:, 0::4] = mat & 0x03
        out[:, 1::4] = (mat >> 2) & 0x03
        out[:, 2::4] = (mat >> 4) & 0x03
        out[:, 3::4] = (mat >> 6) & 0x03
        cols = out[:, :dim]
    elif bits == 3:
        n_groups = (dim + 7) // 8
        pad_b = n_groups * 3 - b_per_row
        m_pad = np.pad(mat, ((0, 0), (0, pad_b)), mode="constant") if pad_b else mat
        b0 = m_pad[:, 0::3].astype(np.uint32)
        b1 = m_pad[:, 1::3].astype(np.uint32)
        b2 = m_pad[:, 2::3].astype(np.uint32)
        v = b0 | (b1 << 8) | (b2 << 16)
        g = np.empty((n_rows, n_groups, 8), dtype=np.uint8)
        for s_i in range(8):
            g[:, :, s_i] = ((v >> (3 * s_i)) & 7).astype(np.uint8)
        cols = g.reshape(n_rows, n_groups * 8)[:, :dim]
    else:
        raise ValueError(f"Unsupported bits={bits}")

    return np.ascontiguousarray(cols.reshape(k, m, dim).transpose(0, 2, 1))


# ==============================================================================
# 2. Training-Free Clustering & Covariance Fitting (In-Memory + Memmap)
# ==============================================================================
@torch.no_grad()
def _kmeans_pp(
    x: torch.Tensor,
    k: int,
    *,
    iters: int = DEFAULT_KMEANS_ITERS,
    seed: int = 0,
) -> torch.Tensor:
    """Deterministic Euclidean k-means++ with empty-cluster preservation."""
    n = int(x.shape[0])
    if k >= n:
        return x[:k].clone()
    g = torch.Generator(device=x.device).manual_seed(int(seed))
    first = torch.randint(n, (1,), generator=g, device=x.device)
    c = x[first].clone()
    d2 = (x - c[0:1]).square().sum(dim=1).clamp_min(0.0)
    for _ in range(1, k):
        tot = float(d2.sum().item())
        if tot <= 1e-12:
            idx = torch.randint(n, (1,), generator=g, device=x.device)
        else:
            probs = (d2 / max(tot, 1e-12)).clamp_min(0.0)
            idx = torch.multinomial(probs, 1, generator=g)
        new_c = x[idx]
        c = torch.cat([c, new_c], dim=0)
        d2 = torch.minimum(d2, (x - new_c).square().sum(dim=1).clamp_min(0.0))

    for _ in range(iters):
        assigns = []
        for s0 in range(0, n, 32768):
            assigns.append(torch.cdist(x[s0 : s0 + 32768], c).argmin(dim=1))
        a = torch.cat(assigns, dim=0)
        cnt = torch.bincount(a, minlength=k).float()
        sums = torch.zeros_like(c).index_add_(0, a, x)
        c = torch.where((cnt == 0)[:, None], c, sums / cnt.clamp_min(1.0)[:, None])
    return c


def _eigh_cov_f64(cov_f64: torch.Tensor, ev_threshold: float = 0.99) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric float64 eigendecomposition (descending eigenvalues) + k_top."""
    d = int(cov_f64.shape[0])
    c_sym = 0.5 * (cov_f64 + cov_f64.T)
    ev, evec = torch.linalg.eigh(c_sym)
    ev = ev.flip(0).clamp_min(0.0)
    evec = evec.flip(1)
    tot = float(ev.sum().item())
    if tot <= 1e-12:
        k_top = 1
    else:
        csum = torch.cumsum(ev, dim=0) / tot
        k_top = int(torch.searchsorted(csum, torch.tensor(ev_threshold, dtype=ev.dtype, device=ev.device)).item()) + 1
    k_top = max(1, min(k_top, d - 1))
    return ev, evec, k_top


def _iter_token_chunks(
    source: torch.Tensor | np.ndarray,
    chunk_size: int,
    device: torch.device,
):
    """Yield float32 (B, D) chunks on `device` from a 2D/3D torch Tensor or numpy memmap."""
    if isinstance(source, torch.Tensor):
        flat = source.reshape(-1, int(source.shape[-1]))
        n = int(flat.shape[0])
        for s0 in range(0, n, chunk_size):
            yield flat[s0 : s0 + chunk_size].to(device=device, dtype=torch.float32)
    else:
        d = int(source.shape[-1])
        flat = source.reshape(-1, d)
        n = int(flat.shape[0])
        for s0 in range(0, n, chunk_size):
            yield torch.from_numpy(np.asarray(flat[s0 : s0 + chunk_size], dtype=np.float32)).to(device)


@torch.no_grad()
def _fit_simple_local_core(
    source: torch.Tensor | np.ndarray,
    *,
    ks: Sequence[int] = (1, 4, 8, 16, 32),
    ev_threshold: float = 0.99,
    n_kmeans: int = DEFAULT_KMEANS_SAMPLES,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    shrink_n0: float = DEFAULT_SHRINK_N0,
    seed: int = 0,
    device: torch.device | None = None,
    chunk_size: int = 32768,
) -> dict[str, Any]:
    """Core chunked fitter shared by in-memory tensors and FP16 disk memmaps."""
    if source.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tokens, got shape {tuple(source.shape)}")
    dim = int(source.shape[-1])
    n_total = int(source.size // dim) if isinstance(source, np.ndarray) else int(source.numel() // dim)
    if n_total < 2:
        raise ValueError(f"Need at least 2 tokens, got {n_total}")

    dev = device if device is not None else (
        source.device if isinstance(source, torch.Tensor) else torch.device("cpu")
    )
    ks_sorted = sorted(set(int(k) for k in ks))
    if 1 not in ks_sorted:
        ks_sorted = [1] + ks_sorted
    ks_local = [k for k in ks_sorted if k > 1]

    # Pass 1: exact global mean + deterministic subsample for k-means
    rng = np.random.default_rng(int(seed))
    n_samp = min(int(n_kmeans), n_total)
    samp_indices = np.sort(rng.choice(n_total, size=n_samp, replace=False)) if ks_local else np.empty(0, dtype=np.int64)
    samp_cursor = 0
    samp_parts: list[torch.Tensor] = []

    sum_g = torch.zeros(dim, dtype=torch.float64, device=dev)
    offset = 0
    for chunk in _iter_token_chunks(source, chunk_size, dev):
        m = int(chunk.shape[0])
        sum_g += chunk.double().sum(dim=0)
        if ks_local and samp_cursor < len(samp_indices):
            end = offset + m
            hi = int(np.searchsorted(samp_indices, end, side="left"))
            if hi > samp_cursor:
                local_idx = torch.from_numpy(samp_indices[samp_cursor:hi] - offset).to(device=dev, dtype=torch.long)
                samp_parts.append(chunk[local_idx])
                samp_cursor = hi
        offset += m

    mu_g = sum_g / float(n_total)

    # Fit k-means++ on subsampled tokens for each K > 1
    cents_by_k: dict[int, torch.Tensor] = {}
    if ks_local:
        sample_t = torch.cat(samp_parts, dim=0)
        samp_parts.clear()
        for k in ks_local:
            cents_by_k[k] = _kmeans_pp(sample_t, min(k, int(sample_t.shape[0])), iters=DEFAULT_KMEANS_ITERS, seed=seed)
        del sample_t

    # Pass 2: exact global covariance + shifted per-cluster (s1, s2, cnt) for all K > 1
    s2_g = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    s1_by_k = {k: torch.zeros((int(cents_by_k[k].shape[0]), dim), dtype=torch.float64, device=dev) for k in ks_local}
    s2_by_k = {k: torch.zeros((int(cents_by_k[k].shape[0]), dim, dim), dtype=torch.float64, device=dev) for k in ks_local}
    cnt_by_k = {k: torch.zeros((int(cents_by_k[k].shape[0]),), dtype=torch.float64, device=dev) for k in ks_local}

    for chunk in _iter_token_chunks(source, chunk_size, dev):
        z_g = chunk.double() - mu_g[None, :]
        s2_g += z_g.T @ z_g
        for k in ks_local:
            c_k = cents_by_k[k]
            k_cur = int(c_k.shape[0])
            a = torch.cdist(chunk, c_k).argmin(dim=1)
            order = torch.argsort(a)
            x_ord = chunk[order]
            counts = torch.bincount(a, minlength=k_cur)
            off = 0
            for j in range(k_cur):
                cj = int(counts[j].item())
                if cj == 0:
                    continue
                xj = x_ord[off : off + cj].double() - c_k[j].double()
                s1_by_k[k][j] += xj.sum(dim=0)
                s2_by_k[k][j] += xj.T @ xj
                cnt_by_k[k][j] += float(cj)
                off += cj

    cov_g_pop = 0.5 * ((s2_g / float(n_total)) + (s2_g / float(n_total)).T)
    cov_g_sample = 0.5 * ((s2_g / float(max(n_total - 1, 1))) + (s2_g / float(max(n_total - 1, 1))).T)
    ev_g, evec_g, k_top_g = _eigh_cov_f64(cov_g_sample, ev_threshold=ev_threshold)

    mu_g_cpu = mu_g.cpu()
    cov_g_sample_cpu = cov_g_sample.cpu()
    cov_g_pop_cpu = cov_g_pop.cpu()

    models: dict[int, dict[str, Any]] = {
        1: {
            "K": 1,
            "K_requested": 1,
            "D": dim,
            "n_tokens": n_total,
            "mu": mu_g_cpu[None, :],
            "mu_global": mu_g_cpu,
            "counts": torch.tensor([float(n_total)], dtype=torch.float64),
            "covs": cov_g_sample_cpu[None, :, :],
            "covs_pop": cov_g_pop_cpu[None, :, :],
            "eigvals": ev_g.cpu()[None, :],
            "eigvecs": evec_g.cpu()[None, :, :],
            "k_tops": [int(k_top_g)],
            "cov_within": cov_g_pop_cpu,
            "cov_between": torch.zeros((dim, dim), dtype=torch.float64),
            "within_evals": ev_g.cpu(),
            "within_evecs": evec_g.cpu(),
            "within_k_top": int(k_top_g),
            "n_dropped_clusters": 0,
        }
    }

    # Drop tiny clusters (< min_cluster_size) if any, and finalize per-K local + pooled within covariances
    for k in ks_local:
        keep_mask = cnt_by_k[k] >= float(min_cluster_size)
        n_keep = int(keep_mask.sum().item())
        if n_keep == 0:
            best_j = int(torch.argmax(cnt_by_k[k]).item())
            keep_mask[best_j] = True
            n_keep = 1
        n_drop = int(cents_by_k[k].shape[0]) - n_keep
        if n_drop > 0:
            c_kept = cents_by_k[k][keep_mask].contiguous()
            cents_by_k[k] = c_kept
            s1_new = torch.zeros((n_keep, dim), dtype=torch.float64, device=dev)
            s2_new = torch.zeros((n_keep, dim, dim), dtype=torch.float64, device=dev)
            cnt_new = torch.zeros((n_keep,), dtype=torch.float64, device=dev)
            for chunk in _iter_token_chunks(source, chunk_size, dev):
                a = torch.cdist(chunk, c_kept).argmin(dim=1)
                order = torch.argsort(a)
                x_ord = chunk[order]
                counts = torch.bincount(a, minlength=n_keep)
                off = 0
                for j in range(n_keep):
                    cj = int(counts[j].item())
                    if cj == 0:
                        continue
                    xj = x_ord[off : off + cj].double() - c_kept[j].double()
                    s1_new[j] += xj.sum(dim=0)
                    s2_new[j] += xj.T @ xj
                    cnt_new[j] += float(cj)
                    off += cj
            s1_by_k[k] = s1_new
            s2_by_k[k] = s2_new
            cnt_by_k[k] = cnt_new

        c_k = cents_by_k[k].double()
        k_eff = int(c_k.shape[0])
        cnt_k = cnt_by_k[k]
        m_shift = s1_by_k[k] / cnt_k.clamp_min(1.0)[:, None]
        mus_k = c_k + m_shift

        # Exact scatter S_c = sum_{i in c} (x_i - mu_c)(x_i - mu_c)^T
        scatter_k = s2_by_k[k] - cnt_k[:, None, None] * (m_shift[:, :, None] * m_shift[:, None, :])
        scatter_k = 0.5 * (scatter_k + scatter_k.transpose(1, 2))

        # Population per-cluster cov (exact law of total covariance: Sigma_global_pop = Sigma_within + Sigma_between)
        covs_pop = scatter_k / cnt_k.clamp_min(1.0)[:, None, None]
        cov_within = scatter_k.sum(dim=0) / float(n_total)
        cov_within = 0.5 * (cov_within + cov_within.T)

        diff_mu = mus_k - mu_g[None, :]
        weights_c = cnt_k / float(n_total)
        cov_between = (diff_mu * weights_c[:, None]).T @ diff_mu
        cov_between = 0.5 * (cov_between + cov_between.T)

        # Unbiased per-cluster cov + optional light shrinkage toward global cov for small clusters
        cov_raw = scatter_k / (cnt_k - 1.0).clamp_min(1.0)[:, None, None]
        if shrink_n0 > 0.0:
            w_loc = (cnt_k / (cnt_k + float(shrink_n0)))[:, None, None]
            cov_use = w_loc * cov_raw + (1.0 - w_loc) * cov_g_sample[None, :, :]
        else:
            cov_use = cov_raw
        cov_use = 0.5 * (cov_use + cov_use.transpose(1, 2))

        ev_list, evec_list, k_tops = [], [], []
        for j in range(k_eff):
            ev_j, evec_j, kt_j = _eigh_cov_f64(cov_use[j], ev_threshold=ev_threshold)
            ev_list.append(ev_j.cpu())
            evec_list.append(evec_j.cpu())
            k_tops.append(int(kt_j))

        w_ev, w_evec, w_kt = _eigh_cov_f64(cov_within, ev_threshold=ev_threshold)

        models[k] = {
            "K": k_eff,
            "K_requested": k,
            "D": dim,
            "n_tokens": n_total,
            "mu": mus_k.cpu(),
            "mu_global": mu_g_cpu,
            "counts": cnt_k.cpu(),
            "covs": cov_use.cpu(),
            "covs_pop": covs_pop.cpu(),
            "eigvals": torch.stack(ev_list, dim=0),
            "eigvecs": torch.stack(evec_list, dim=0),
            "k_tops": k_tops,
            "cov_within": cov_within.cpu(),
            "cov_between": cov_between.cpu(),
            "within_evals": w_ev.cpu(),
            "within_evecs": w_evec.cpu(),
            "within_k_top": int(w_kt),
            "n_dropped_clusters": n_drop,
        }

    return {
        "D": dim,
        "n_tokens": n_total,
        "ev_threshold": float(ev_threshold),
        "mu_global": mu_g_cpu,
        "cov_global_pop": cov_g_pop_cpu,
        "cov_global_sample": cov_g_sample_cpu,
        "by_k": models,
    }


def fit_simple_local_scale(
    tokens: torch.Tensor,
    *,
    ks: Sequence[int] = (1, 4, 8, 16, 32),
    ev_threshold: float = 0.99,
    n_kmeans: int = DEFAULT_KMEANS_SAMPLES,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    shrink_n0: float = DEFAULT_SHRINK_N0,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Fit Global (K=1), Local-K, and pooled within-cluster subspaces from an in-memory token tensor."""
    return _fit_simple_local_core(
        tokens,
        ks=ks,
        ev_threshold=ev_threshold,
        n_kmeans=n_kmeans,
        min_cluster_size=min_cluster_size,
        shrink_n0=shrink_n0,
        seed=seed,
        device=device,
    )


def fit_simple_local_from_memmap(
    memmap_arr: np.ndarray,
    *,
    ks: Sequence[int] = (1, 4, 8, 16, 32),
    ev_threshold: float = 0.99,
    n_kmeans: int = DEFAULT_KMEANS_SAMPLES,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    shrink_n0: float = DEFAULT_SHRINK_N0,
    seed: int = 0,
    device: torch.device | None = None,
    chunk_size: int = 32768,
) -> dict[str, Any]:
    """Streaming-friendly fitter over an FP16 numpy memmap (< 250 MiB RAM even at 1024 px)."""
    return _fit_simple_local_core(
        memmap_arr,
        ks=ks,
        ev_threshold=ev_threshold,
        n_kmeans=n_kmeans,
        min_cluster_size=min_cluster_size,
        shrink_n0=shrink_n0,
        seed=seed,
        device=device,
        chunk_size=chunk_size,
    )


# ==============================================================================
# 3. Shared Float64 Cholesky Cache & 4/3/2-Bit LDCT-GPTQ Quantizer
# ==============================================================================
def _cholesky_upper_inv_f64(h_p: torch.Tensor) -> torch.Tensor:
    d = int(h_p.shape[0])
    eye = torch.eye(d, dtype=torch.float64, device=h_p.device)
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
    raise RuntimeError("Float64 Cholesky factorization failed")


class SimpleCholeskyCache:
    """Shares float64 rotated Hessians & Cholesky factors across 4/3/2-bit GPTQ calls."""

    def __init__(self, d: int, device: torch.device | str = "cpu", gamma: float = GPTQ_GAMMA) -> None:
        self.d = int(d)
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.dct_dev = dct2_matrix_f64(self.d, device=self.device)
        self._cache: dict[Any, dict[str, torch.Tensor]] = {}

    @torch.no_grad()
    def get(self, key: Any, covs_cpu: torch.Tensor) -> dict[str, torch.Tensor]:
        if key in self._cache:
            return self._cache[key]
        if covs_cpu.ndim == 2:
            covs_cpu = covs_cpu[None, :, :]
        k = int(covs_cpu.shape[0])
        d = self.d
        c_dev = covs_cpu.to(device=self.device, dtype=torch.float64)
        c_dev = 0.5 * (c_dev + c_dev.transpose(1, 2))
        t = self.dct_dev
        h_raw = torch.matmul(torch.matmul(t[None, :, :], c_dev), t.T[None, :, :])
        h_raw = 0.5 * (h_raw + h_raw.transpose(1, 2))

        tr_means = torch.diagonal(c_dev, dim1=1, dim2=2).sum(dim=1) / float(max(d, 1))
        damps = (self.gamma * tr_means).clamp_min(1e-12) if self.gamma > 0.0 else torch.full_like(tr_means, 1e-12)
        h_g = h_raw.clone()
        diag_idx = torch.arange(d, device=self.device)
        h_g[:, diag_idx, diag_idx] += damps[:, None]

        perms = torch.empty((k, d), dtype=torch.long, device=self.device)
        inv_perms = torch.empty((k, d), dtype=torch.long, device=self.device)
        r_ups = torch.empty((k, d, d), dtype=torch.float64, device=self.device)
        diag_cpu = torch.diagonal(h_g, dim1=1, dim2=2).cpu().tolist()
        for c_i in range(k):
            p_list = sorted(range(d), key=lambda i: (-float(diag_cpu[c_i][i]), i))
            p_t = torch.tensor(p_list, dtype=torch.long, device=self.device)
            perms[c_i] = p_t
            inv_perms[c_i] = torch.argsort(p_t)
            r_ups[c_i] = _cholesky_upper_inv_f64(h_g[c_i][p_t][:, p_t])

        entry = {
            "h_raw_cpu": h_raw.cpu(),
            "h_g_cpu": h_g.cpu(),
            "perms_cpu": perms.cpu(),
            "inv_perms_cpu": inv_perms.cpu(),
            "r_ups_cpu": r_ups.cpu(),
        }
        self._cache[key] = entry
        return entry


def _peak_scales_fp16(w: torch.Tensor, bits: int) -> torch.Tensor:
    max_abs = w.abs().amax(dim=1)
    if bits == 4:
        raw = max_abs / 7.0
    elif bits == 3:
        raw = max_abs / 3.0
    elif bits == 2:
        raw = max_abs * (2.0 / 3.0)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return raw.clamp_min(1e-7).to(torch.float16)


def _quantize_step(x: torch.Tensor, s_eff: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    if bits == 4:
        q_s = torch.clamp(torch.round(x / s_eff), -7.0, 7.0)
        return q_s * s_eff, (q_s + 8.0).to(torch.uint8)
    if bits == 3:
        q_s = torch.clamp(torch.round(x / s_eff), -3.0, 3.0)
        return q_s * s_eff, (q_s + 4.0).to(torch.uint8)
    if bits == 2:
        u_c = torch.clamp(torch.round(x / s_eff + 1.5), 0.0, 3.0)
        return (u_c - 1.5) * s_eff, u_c.to(torch.uint8)
    raise ValueError(f"Unsupported bits={bits}")


def _dequantize_codes(u_codes: np.ndarray, scales_16: np.ndarray, bits: int) -> torch.Tensor:
    u = torch.from_numpy(u_codes.astype(np.float64))
    sc = torch.from_numpy(scales_16.astype(np.float32)).double()[:, None, :]
    if bits == 4:
        return (u - 8.0) * sc
    if bits == 3:
        return (u - 4.0) * sc
    if bits == 2:
        return (u - 1.5) * sc
    raise ValueError(f"Unsupported bits={bits}")


SUPPORTED_SCORE_MODES = (
    "residual",
    "ppca_nll",
    "ppca_maha",
    "ppca_specw",
    "ppca_specw_nll",
    "bounded_divm",
    "top2_divm",
)


def _polar_orthonormalize_f64(u_hat_dev: torch.Tensor) -> torch.Tensor:
    """Symmetric Polar re-orthonormalization U(U^T U)^{-1/2}, preserving per-column eigenvector alignment."""
    gram = torch.matmul(u_hat_dev.transpose(1, 2), u_hat_dev)
    gram = 0.5 * (gram + gram.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(gram)
    inv_sqrt = torch.matmul(
        evecs * evals.clamp_min(1e-12).rsqrt()[:, None, :],
        evecs.transpose(1, 2),
    )
    return torch.matmul(u_hat_dev, inv_sqrt)


def int8_res_centroid_bytes(k: int, dim: int) -> int:
    """Exact serialized bytes for INT8-residual centroids: FP16 mu_global + K * (FP16 scale + D int8 codes)."""
    return 2 * int(dim) + int(k) * (int(dim) + 2)


def _encode_int8_res_centroids(
    mus_f64: torch.Tensor,
    mu_global_f64: torch.Tensor,
) -> tuple[torch.Tensor, bytes]:
    """Compress K centroids around FP16 mu_global via per-cluster INT8 residuals with exact byte round-trip."""
    mu_g_16 = np.ascontiguousarray(mu_global_f64.detach().cpu().numpy(), dtype=np.float16)
    mu_g_rec = mu_g_16.astype(np.float64)
    mus_np = mus_f64.detach().cpu().numpy().astype(np.float64)
    res = mus_np - mu_g_rec[None, :]
    scales_16 = np.ascontiguousarray(
        np.maximum(np.max(np.abs(res), axis=1) / 127.0, 1e-6).astype(np.float16)
    )
    s_f64 = np.maximum(scales_16.astype(np.float64), 1e-6)
    codes = np.ascontiguousarray(np.clip(np.rint(res / s_f64[:, None]), -127, 127).astype(np.int8))
    raw = mu_g_16.tobytes() + scales_16.tobytes() + codes.tobytes()
    k, d = int(mus_np.shape[0]), int(mus_np.shape[1])
    assert len(raw) == int8_res_centroid_bytes(k, d)
    # Exact decode from serialized bytes
    dec_g = np.frombuffer(raw[: 2 * d], dtype=np.float16).astype(np.float64)
    off = 2 * d
    dec_s = np.frombuffer(raw[off : off + 2 * k], dtype=np.float16).astype(np.float64)
    dec_c = np.frombuffer(raw[off + 2 * k :], dtype=np.int8).reshape(k, d).astype(np.float64)
    rec = dec_g[None, :] + dec_c * np.maximum(dec_s, 1e-6)[:, None]
    return torch.from_numpy(rec.astype(np.float32)), raw


def _encode_fp32_roundtrip(t: torch.Tensor) -> tuple[torch.Tensor, bytes]:
    arr = np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy())
    raw = arr.tobytes()
    dec = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(arr.shape).copy()).float()
    return dec, raw


def _ppca_scalar_bytes(score_mode: str, k: int) -> int:
    if score_mode in ("ppca_nll", "ppca_specw_nll"):
        return 12 * int(k)
    if score_mode in ("ppca_maha", "ppca_specw"):
        return 8 * int(k)
    if score_mode == "bounded_divm":
        return 4 * int(k)
    return 0


def _compute_complement_ppca_params(
    covs_cpu: torch.Tensor,
    counts_cpu: torch.Tensor,
    q_list_cpu: list[torch.Tensor],
    *,
    score_mode: str,
    ppca_damp: float = 0.01,
) -> dict[str, Any]:
    """Compute exact Complement-PPCA inverse-covariance & log-det parameters from post-QR bases Q_c."""
    k = len(q_list_cpu)
    d = int(covs_cpu.shape[1])
    counts_f64 = counts_cpu.to(dtype=torch.float64)
    pis = counts_f64 / counts_f64.sum().clamp_min(1.0)
    traces = torch.diagonal(covs_cpu.to(dtype=torch.float64), dim1=1, dim2=2).sum(dim=1)
    lbar_scale = float((pis * traces).sum().item()) / float(max(d, 1))
    eps = max(float(ppca_damp) * lbar_scale, 1e-8)

    alphas = torch.empty((k,), dtype=torch.float64)
    w_scalars = torch.zeros((k,), dtype=torch.float64)
    b_raw = torch.zeros((k,), dtype=torch.float64)
    w_cols_list: list[torch.Tensor] = []

    use_specw = score_mode in ("ppca_specw", "ppca_specw_nll")
    use_nll = score_mode in ("ppca_nll", "ppca_specw_nll")

    for c_i in range(k):
        q_c = q_list_cpu[c_i].to(dtype=torch.float64)  # (D, m_c)
        m_c = int(q_c.shape[1])
        d_top = max(d - m_c, 1)
        cov_c = covs_cpu[c_i].to(dtype=torch.float64)
        t_c = float(traces[c_i].item())
        col_vars = (q_c * (cov_c @ q_c)).sum(dim=0).clamp_min(0.0)  # (m_c,)
        e_c = float(col_vars.sum().item())

        sig_comp_raw = max(e_c / float(max(m_c, 1)), 0.0) + eps
        sig_top_raw = max(t_c - e_c, 0.0) / float(d_top) + eps
        sig_top = max(sig_top_raw, sig_comp_raw)
        alpha_c = 1.0 / sig_top
        alphas[c_i] = alpha_c

        if use_specw:
            lam_tilde = col_vars + eps
            lam_eff = lam_tilde.clamp_max(sig_top)
            w_col = (1.0 / lam_eff - alpha_c).clamp_min(0.0)
            w_cols_list.append(w_col)
            if use_nll:
                b_raw[c_i] = (
                    float(d_top) * math.log(sig_top)
                    + float(torch.log(lam_eff).sum().item())
                    - 2.0 * math.log(max(float(pis[c_i].item()), 1e-8))
                )
        else:
            w_c = max(1.0 / sig_comp_raw - alpha_c, 0.0)
            w_scalars[c_i] = w_c
            if use_nll:
                b_raw[c_i] = (
                    float(d_top) * math.log(sig_top)
                    + float(m_c) * math.log(sig_comp_raw)
                    - 2.0 * math.log(max(float(pis[c_i].item()), 1e-8))
                )

    b_shift = (b_raw - b_raw.min()) if use_nll else torch.zeros((k,), dtype=torch.float64)
    return {
        "alpha": alphas,
        "w_scalar": w_scalars,
        "w_cols": w_cols_list,
        "b_shift": b_shift,
    }


@torch.no_grad()
def quantize_bases_gptq(
    u_true_cpu: torch.Tensor,
    covs_cpu: torch.Tensor,
    counts_cpu: torch.Tensor,
    cache: SimpleCholeskyCache,
    cache_key: Any,
    *,
    bits: int = 4,
    sides: Sequence[str] | None = None,
    ortho_mode: str = "qr",
) -> tuple[torch.Tensor, bytes, dict[str, Any]]:
    """Quantize (K, D, m) orthonormal bases via 4/3/2-bit LDCT-GPTQ + QR (or exact FP32 if bits==32)."""
    k, d, m = int(u_true_cpu.shape[0]), int(u_true_cpu.shape[1]), int(u_true_cpu.shape[2])
    dev = cache.device
    t_dct = cache.dct_dev
    if covs_cpu.ndim == 2:
        covs_cpu = covs_cpu[None, :, :]
    u_dev = u_true_cpu.to(device=dev, dtype=torch.float64)
    c_dev = covs_cpu.to(device=dev, dtype=torch.float64)
    n_w = counts_cpu.to(device=dev, dtype=torch.float64)
    w_sum = max(float(n_w.sum().item()), 1.0)

    exact_e_vec = (u_dev * torch.matmul(c_dev, u_dev)).sum(dim=(1, 2))

    t_enc0 = perf_counter()
    if bits == 32 or m == 0:
        encode_ms = (perf_counter() - t_enc0) * 1000.0
        q_dev = u_dev.float()
        e_scale = float((n_w * exact_e_vec).sum().item() / w_sum)
        return q_dev, b"", {
            "raw_basis_bytes": k * d * m * 4,
            "delta_spec_norm": 0.0,
            "min_sigma_min": 1.0,
            "orthonorm_fro_err": 0.0,
            "build_energy_ratio": 1.0,
            "prop1_delta_lt_1_frac": 1.0,
            "prop1_bound_pass_frac": 1.0,
            "prop1_bound_holds": 1,
            "encode_ms": encode_ms,
            "load_ms": 0.0,
            "scale_e_post": e_scale,
            "per_cluster_e_post": exact_e_vec.detach().cpu().tolist(),
        }

    w_dev = torch.matmul(t_dct[None, :, :], u_dev)
    scales_16 = _peak_scales_fp16(w_dev, bits)
    s_eff = scales_16.float().double()

    h_entry = cache.get(cache_key, covs_cpu)
    h_raw_dev = h_entry["h_raw_cpu"].to(device=dev)
    perms = h_entry["perms_cpu"].to(device=dev)
    inv_perms = h_entry["inv_perms_cpu"].to(device=dev)
    r_up = h_entry["r_ups_cpu"].to(device=dev)

    p_idx = perms[:, :, None].expand(k, d, m)
    w_work = torch.gather(w_dev, dim=1, index=p_idx).clone()
    u_codes_p = torch.empty((k, d, m), dtype=torch.uint8, device=dev)
    for i in range(d):
        w_i = w_work[:, i, :]
        w_q, u_c = _quantize_step(w_i, s_eff, bits)
        u_codes_p[:, i, :] = u_c
        err = w_i - w_q
        if i + 1 < d:
            coeff = r_up[:, i, i + 1 :] / r_up[:, i, i : i + 1]
            w_work[:, i + 1 :, :] -= coeff[:, :, None] * err[:, None, :]

    inv_idx = inv_perms[:, :, None].expand(k, d, m)
    u_codes_dev = torch.gather(u_codes_p, dim=1, index=inv_idx)
    encode_ms = (perf_counter() - t_enc0) * 1000.0

    # Exact bit-level pack & round-trip unpack
    u_np = u_codes_dev.cpu().numpy()
    sc_np = np.ascontiguousarray(scales_16.cpu().numpy(), dtype=np.float16)
    packed_codes = pack_unsigned_nbits(u_np, bits)
    packed_scales = sc_np.tobytes()
    packed_basis = packed_codes + packed_scales
    expected_b = k * m * bytes_per_col(d, bits)
    assert len(packed_basis) == expected_b, f"Basis bytes {len(packed_basis)} != {expected_b}"

    t_ld0 = perf_counter()
    unpacked_u = unpack_unsigned_nbits(packed_codes, k, d, m, bits)
    assert np.array_equal(unpacked_u, u_np), f"{bits}-bit pack/unpack round-trip mismatch"
    dec_sc = np.frombuffer(packed_scales, dtype=np.float16).reshape(k, m)
    w_dec_dev = _dequantize_codes(unpacked_u, dec_sc, bits).to(device=dev)
    u_hat_dev = torch.matmul(t_dct.T[None, :, :], w_dec_dev)
    if ortho_mode == "polar":
        q_f64 = _polar_orthonormalize_f64(u_hat_dev)
    elif ortho_mode == "qr":
        q_f64, _ = torch.linalg.qr(u_hat_dev, mode="reduced")
    else:
        raise ValueError(f"Unsupported ortho_mode={ortho_mode!r}")
    q_dev = q_f64.float()
    load_ms = (perf_counter() - t_ld0) * 1000.0

    # Proposition 1 telemetry
    delta = w_dec_dev - w_dev
    obj_hr_vec = (delta * torch.matmul(h_raw_dev, delta)).sum(dim=(1, 2))
    delta_norms = torch.linalg.matrix_norm(delta, ord=2)
    svals = torch.linalg.svdvals(u_hat_dev)
    sigma_mins = svals[:, -1]

    eye_m = torch.eye(m, dtype=torch.float64, device=dev)[None, :, :]
    ortho_errs = torch.linalg.matrix_norm(torch.matmul(q_f64.transpose(1, 2), q_f64) - eye_m, ord="fro")

    post_e_vec = (q_f64 * torch.matmul(c_dev, q_f64)).sum(dim=(1, 2))
    rhs = obj_hr_vec / sigma_mins.square().clamp_min(1e-12)
    if sides is None:
        side_list = ["minor"] * k
    else:
        side_list = list(sides)
    holds_list = []
    for c_i in range(k):
        if side_list[c_i] == "minor":
            diff_c = float((post_e_vec[c_i] - exact_e_vec[c_i]).item())
            holds_list.append((-1e-5 <= diff_c) and (diff_c <= float(rhs[c_i].item()) + 1e-5))
        else:
            # For top-PCA clusters, Ky Fan guarantees post_e <= exact_e and full-rank stability sigma_min > 0
            diff_c = float((exact_e_vec[c_i] - post_e_vec[c_i]).item())
            holds_list.append((-1e-5 <= diff_c) and (float(sigma_mins[c_i].item()) > 0.0))

    w_exact = float((n_w * exact_e_vec).sum().item())
    w_post = float((n_w * post_e_vec).sum().item())
    e_scale = w_post / w_sum

    return q_dev, packed_basis, {
        "raw_basis_bytes": len(packed_basis),
        "delta_spec_norm": float(delta_norms.max().item()),
        "min_sigma_min": float(sigma_mins.min().item()),
        "orthonorm_fro_err": float(ortho_errs.max().item()),
        "build_energy_ratio": w_post / max(w_exact, 1e-12),
        "prop1_delta_lt_1_frac": float((delta_norms < 1.0).float().mean().item()),
        "prop1_bound_pass_frac": float(np.mean(holds_list)),
        "prop1_bound_holds": int(all(holds_list)),
        "encode_ms": encode_ms,
        "load_ms": load_ms,
        "scale_e_post": e_scale,
        "per_cluster_e_post": post_e_vec.detach().cpu().tolist(),
    }


# ==============================================================================
# 4. Budget Allocation & Bank Encoders (Local-K + Shared-K / Shared-W)
# ==============================================================================
def _default_scale_weights(n_scales: int) -> tuple[float, ...]:
    if n_scales == 1:
        return (1.0,)
    if n_scales == 2:
        return (0.4, 0.6)
    if n_scales == 3:
        return (0.2, 0.3, 0.5)
    return tuple(1.0 / n_scales for _ in range(n_scales))


def _allocate_cols_multiscale(
    avail_bytes: int,
    fixed_per_scale: list[int],
    cost_per_col_per_scale: list[int],
    caps: list[int],
    budget_splits: Sequence[float] | None = None,
) -> list[int]:
    """Allocate integer column counts across 1/2/3 scales with automatic spillover when a scale hits cap."""
    n_s = len(caps)
    if budget_splits is None:
        splits = [1.0 / n_s] * n_s
    else:
        tot = sum(float(x) for x in budget_splits)
        splits = [float(x) / tot for x in budget_splits]

    rem_total = avail_bytes - sum(fixed_per_scale)
    if rem_total <= 0:
        raise ValueError(f"Budget too small for fixed overhead: avail={avail_bytes}, fixed={fixed_per_scale}")

    ms = [0] * n_s
    # Initial proportional share of remaining column bytes
    for i in range(n_s):
        share = int(math.floor(rem_total * splits[i]))
        ms[i] = min(caps[i], share // max(cost_per_col_per_scale[i], 1))

    # Spillover pass: greedily distribute leftover bytes to uncapped scales
    used = sum(fixed_per_scale[i] + ms[i] * cost_per_col_per_scale[i] for i in range(n_s))
    left = avail_bytes - used
    changed = True
    while changed and left > 0:
        changed = False
        for i in range(n_s):
            c_i = cost_per_col_per_scale[i]
            if ms[i] < caps[i] and left >= c_i:
                ms[i] += 1
                left -= c_i
                changed = True

    if any(m < 1 for m in ms):
        raise ValueError(
            f"Infeasible column allocation: avail={avail_bytes}, fixed={fixed_per_scale}, "
            f"cost_per_col={cost_per_col_per_scale}, caps={caps}, allocated={ms}"
        )
    return ms


def _select_cluster_side(
    k_top: int,
    dim: int,
    m_budget: int | None,
    side_mode: str,
) -> tuple[str, int]:
    """Choose ('top' or 'minor', col_count) for a single cluster under side_mode."""
    k_minor = max(1, dim - k_top)
    if side_mode == "minor":
        m = k_minor if m_budget is None else min(k_minor, m_budget)
        return "minor", max(1, m)
    if side_mode == "adaptive":
        if k_top <= dim // 2:
            m = k_top if m_budget is None else min(k_top, m_budget)
            return "top", max(1, m)
        m = k_minor if m_budget is None else min(k_minor, m_budget)
        return "minor", max(1, m)
    if side_mode == "safe_adaptive":
        # Pick PCA ("top") ONLY if k_top <= D/2 AND budget fits >= 0.9 * k_top
        fits_top = (m_budget is None) or (m_budget >= int(math.ceil(0.9 * k_top)))
        if k_top <= dim // 2 and fits_top:
            m = k_top if m_budget is None else min(k_top, m_budget)
            return "top", max(1, m)
        m = k_minor if m_budget is None else min(k_minor, m_budget)
        return "minor", max(1, m)
    raise ValueError(f"Unsupported side_mode={side_mode!r}")


def _encode_fp16_roundtrip(t: torch.Tensor) -> tuple[torch.Tensor, bytes]:
    arr = np.ascontiguousarray(t.detach().cpu().to(torch.float16).numpy())
    raw = arr.tobytes()
    dec = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).reshape(arr.shape).copy()).float()
    return dec, raw


def _serialize_ppca_head_params(
    sm: dict[str, Any],
    q_list_cpu: list[torch.Tensor],
    *,
    score_mode: str,
    ppca_damp: float,
    is_fp32: bool,
    dev: torch.device,
) -> tuple[dict[str, Any], bytes, int]:
    """Serialize INT8-residual centroids + exact Complement-PPCA parameters with bit-exact round-trip."""
    k_eff = int(sm["K"])
    d = int(sm["D"])
    payload_extra = bytearray()
    fp32_extra = 0

    # 1) Full centroids (exact FP32 when bits==32, else INT8 residuals around FP16 mu_global)
    if is_fp32:
        mu_full_dev = sm["mu"].float().to(dev)
        fp32_extra += k_eff * d * 4
    else:
        mu_full_cpu, cent_bytes = _encode_int8_res_centroids(sm["mu"], sm["mu_global"])
        payload_extra.extend(cent_bytes)
        mu_full_dev = mu_full_cpu.to(dev)

    if score_mode == "top2_divm":
        return {
            "mu_full": mu_full_dev,
            "ppca_alpha": None,
            "ppca_w_scalar": None,
            "ppca_w_cols": None,
            "ppca_b": None,
        }, bytes(payload_extra), fp32_extra

    params = _compute_complement_ppca_params(
        sm["covs"], sm["counts"], q_list_cpu, score_mode=score_mode, ppca_damp=ppca_damp
    )
    use_specw = score_mode in ("ppca_specw", "ppca_specw_nll")
    use_nll = score_mode in ("ppca_nll", "ppca_specw_nll")

    # 2) alpha = 1 / sigma_top^2 (FP32: 4 B/cluster)
    if is_fp32:
        alpha_dev = params["alpha"].float().to(dev)
        fp32_extra += k_eff * 4
    else:
        a_cpu, a_bytes = _encode_fp32_roundtrip(params["alpha"])
        payload_extra.extend(a_bytes)
        alpha_dev = a_cpu.to(dev)

    # 3) Complement precision weights: scalar w_c (FP32) or per-column w_{c,j} (FP32 scale + FP16 norm)
    w_scalar_dev = None
    w_cols_dev: list[torch.Tensor] | None = None
    if score_mode in ("ppca_nll", "ppca_maha"):
        if is_fp32:
            w_scalar_dev = params["w_scalar"].float().to(dev)
            fp32_extra += k_eff * 4
        else:
            w_cpu, w_bytes = _encode_fp32_roundtrip(params["w_scalar"])
            payload_extra.extend(w_bytes)
            w_scalar_dev = w_cpu.to(dev)
    elif use_specw:
        w_cols_dev = []
        if is_fp32:
            for wc in params["w_cols"]:
                w_cols_dev.append(wc.float().to(dev))
                fp32_extra += int(wc.numel()) * 4
        else:
            w_scales = torch.tensor(
                [max(float(wc.max().item()), 1e-8) for wc in params["w_cols"]], dtype=torch.float64
            )
            ws_cpu, ws_bytes = _encode_fp32_roundtrip(w_scales)
            payload_extra.extend(ws_bytes)
            for c_i, wc in enumerate(params["w_cols"]):
                sc_i = float(ws_cpu[c_i].item())
                wn_cpu, wn_bytes = _encode_fp16_roundtrip((wc / sc_i).clamp(0.0, 1.0))
                payload_extra.extend(wn_bytes)
                w_cols_dev.append((wn_cpu * sc_i).to(dev))

    # 4) Relative log-det + prior constant b_shift >= 0 (FP32: 4 B/cluster)
    b_shift_dev = None
    if use_nll:
        if is_fp32:
            b_shift_dev = params["b_shift"].float().to(dev)
            fp32_extra += k_eff * 4
        else:
            b_cpu, b_bytes = _encode_fp32_roundtrip(params["b_shift"])
            payload_extra.extend(b_bytes)
            b_shift_dev = b_cpu.to(dev)

    return {
        "mu_full": mu_full_dev,
        "ppca_alpha": alpha_dev,
        "ppca_w_scalar": w_scalar_dev,
        "ppca_w_cols": w_cols_dev,
        "ppca_b": b_shift_dev,
    }, bytes(payload_extra), fp32_extra


@torch.no_grad()
def encode_local_bank(
    scale_fits: list[dict[str, Any]],
    *,
    ks: Sequence[int] | int = 8,
    bits: int = 4,
    budget_kib: float | None = 256.0,
    side_mode: str = "minor",
    use_proj_mean: bool = True,
    combine: str = "min",
    fusion: str = "fuse_raw",
    cluster_norm: str = "div_m",
    rank_policy: str = "per_cluster",
    score_mode: str = "residual",
    ppca_damp: float = 0.01,
    bound_beta: float = 0.25,
    top_k_gate: int = 2,
    scale_weights: Sequence[float] | None = None,
    budget_splits: Sequence[float] | None = None,
    soft_temp: float = 0.5,
    caches: list[SimpleCholeskyCache] | None = None,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Encode a 1/2/3-scale Global (K=1) or Local-K bank with exact byte accounting.

    Args:
        cluster_norm: Per-cluster score normalization before min/soft combination:
            - ``"div_m"`` (default): divide each cluster's squared residual by its complement
              dimension ``m_c`` to eliminate variable-rank dimensionality bias in ``min_c``.
            - ``"div_energy"``: divide by damped per-cluster expected normal energy
              ``e_c + 0.1 * median(e)`` (stored as FP16, 2 B/cluster).
            - ``"none"``: raw unnormalized squared norm (legacy behavior / global parity).
        rank_policy: How cluster complement column counts ``m_c`` are chosen:
            - ``"per_cluster"``: each cluster keeps ``min(D - k_top_c, m_budget)``.
            - ``"uniform_min"``: all clusters share ``min(min_c(D - k_top_c), m_budget)``,
              guaranteeing zero top-variance leakage and always taking the fast batched GEMM path.
        score_mode: Subspace scoring geometry:
            - ``"residual"`` (default): standard complement residual (legacy parity).
            - ``"ppca_nll"``: exact Complement-PPCA NLL (bounded radial + weighted complement + log-det).
            - ``"ppca_maha"``: Complement-PPCA Mahalanobis (bounded radial + weighted complement, no log-det).
            - ``"ppca_specw"`` / ``"ppca_specw_nll"``: per-column spectral-weighted Complement-PPCA (Polar re-ortho).
            - ``"bounded_divm"``: div_m complement residual + bounded centroid radial term.
            - ``"top2_divm"``: Top-k nearest INT8-residual centroid gating + div_m complement residual.
    """
    dev = torch.device(device)
    n_s = len(scale_fits)
    ks_tuple = tuple([int(ks)] * n_s) if isinstance(ks, int) else tuple(int(k) for k in ks)
    if len(ks_tuple) != n_s:
        raise ValueError(f"len(ks)={len(ks_tuple)} != len(scale_fits)={n_s}")
    if combine not in ("min", "soft", "lse"):
        raise ValueError(f"Unsupported combine={combine!r}")
    if cluster_norm not in ("div_m", "div_energy", "none"):
        raise ValueError(f"Unsupported cluster_norm={cluster_norm!r}")
    if rank_policy not in ("per_cluster", "uniform_min"):
        raise ValueError(f"Unsupported rank_policy={rank_policy!r}")
    if score_mode not in SUPPORTED_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode={score_mode!r}; expected one of {SUPPORTED_SCORE_MODES}")

    is_ppca_family = score_mode != "residual"
    use_specw = score_mode in ("ppca_specw", "ppca_specw_nll")
    ortho_mode = "polar" if use_specw else "qr"
    if is_ppca_family and side_mode != "minor":
        raise ValueError(f"score_mode={score_mode!r} requires side_mode='minor', got {side_mode!r}")

    scale_models = [sf["by_k"][k] for sf, k in zip(scale_fits, ks_tuple)]
    if caches is None:
        caches = [SimpleCholeskyCache(int(sm["D"]), dev) for sm in scale_models]

    # Determine per-scale uniform column target m_budget
    is_fp32 = bits == 32
    header_reserve = 0 if is_fp32 else SIMPLE_BANK_HEADER_BYTES
    budget_bytes = None if (budget_kib is None or is_fp32) else int(round(float(budget_kib) * 1024.0))
    effective_side_mode = side_mode

    if budget_bytes is None:
        # Full complement (or full adaptive) rank per scale
        m_targets: list[int | None] = [None] * n_s
    else:
        # Check if any cluster may use full mean (non-projected or top side)
        b_cols = [bytes_per_col(int(sm["D"]), bits) for sm in scale_models]
        if is_ppca_family:
            fixed_prelim = [
                int8_res_centroid_bytes(int(sm["K"]), int(sm["D"]))
                + _ppca_scalar_bytes(score_mode, int(sm["K"]))
                for sm in scale_models
            ]
            # mu_proj is derived on-the-fly from decoded INT8-residual centroids at load time (0 B extra)
            cpc_prelim = [
                int(sm["K"]) * (b_cols[i] + (2 if use_specw else 0))
                for i, sm in enumerate(scale_models)
            ]
        else:
            e_fixed_per_scale = [
                int(sm["K"]) * 2 if cluster_norm == "div_energy" else 0
                for sm in scale_models
            ]
            # Preliminary estimate assuming minor + proj_mean (or full mean if not use_proj_mean)
            fixed_prelim = [
                e_fixed_per_scale[i] + (0 if use_proj_mean else int(sm["K"]) * 2 * int(sm["D"]))
                for i, sm in enumerate(scale_models)
            ]
            cpc_prelim = [
                int(sm["K"]) * (b_cols[i] + (2 if use_proj_mean else 0))
                for i, sm in enumerate(scale_models)
            ]
        caps = []
        for sm in scale_models:
            d_i = int(sm["D"])
            if side_mode == "minor":
                if rank_policy == "uniform_min":
                    caps.append(max(1, d_i - max(int(kt) for kt in sm["k_tops"])))
                else:
                    caps.append(max(1, d_i - min(int(kt) for kt in sm["k_tops"])))
            else:
                caps.append(max(1, d_i - 1))
        m_prelim = _allocate_cols_multiscale(
            budget_bytes - header_reserve, fixed_prelim, cpc_prelim, caps, budget_splits
        )

        # If safe_adaptive / adaptive selects "top" for any cluster, account for full FP16 means on those clusters
        if (not is_ppca_family) and side_mode != "minor" and use_proj_mean:
            m_cur = list(m_prelim)
            for _ in range(3):
                fixed_adj = []
                cpc_adj = []
                caps_adj = []
                for i, sm in enumerate(scale_models):
                    k_eff, d = int(sm["K"]), int(sm["D"])
                    n_top = 0
                    max_need = 1
                    for kt in sm["k_tops"]:
                        s_c, m_c = _select_cluster_side(int(kt), d, m_cur[i], side_mode)
                        if s_c == "top":
                            n_top += 1
                        max_need = max(max_need, m_c)
                    n_minor = k_eff - n_top
                    fixed_adj.append(e_fixed_per_scale[i] + n_top * 2 * d)
                    cpc_adj.append(k_eff * b_cols[i] + n_minor * 2)
                    caps_adj.append(min(caps[i], max(max_need, m_cur[i] if n_top == 0 else max_need)))
                try:
                    m_next = _allocate_cols_multiscale(
                        budget_bytes - header_reserve, fixed_adj, cpc_adj, caps_adj, budget_splits
                    )
                except ValueError:
                    # Full FP16 means required by 'top' clusters do not fit -> safely fall back to 'minor'
                    m_cur = list(m_prelim)
                    effective_side_mode = "minor"
                    break
                if m_next == m_cur:
                    break
                m_cur = m_next
            m_targets = m_cur
        else:
            m_targets = list(m_prelim)

    # Encode each scale
    comb_code = 0 if combine == "min" else (1 if combine == "soft" else 2)
    actual_header = struct.pack(
        "<4sBBBBf",
        b"SLQ1",
        n_s,
        bits,
        1 if (use_proj_mean and not is_ppca_family) else 0,
        comb_code,
        float(budget_kib or 0.0),
    )
    payload = bytearray()
    heads: list[dict[str, Any]] = []

    raw_fp32_bytes = 0
    tot_enc_ms, tot_load_ms = 0.0, 0.0
    max_delta, min_sigma, max_ortho = 0.0, 1.0, 0.0
    ratios, dlt1_fracs, pass_fracs = [], [], []
    all_holds = 1
    cols_per_scale: list[int] = []
    k_effs: list[int] = []
    k_top_fracs: list[float] = []
    n_top_clusters = 0
    n_total_clusters = 0

    for s_idx, (sm, cache, m_tgt) in enumerate(zip(scale_models, caches, m_targets)):
        k_eff = int(sm["K"])
        d = int(sm["D"])
        k_effs.append(k_eff)
        n_total_clusters += k_eff
        k_top_fracs.append(float(np.mean(sm["k_tops"])) / float(d))

        # Decide side and exact column count per cluster
        sides_c: list[str] = []
        ms_c: list[int] = []
        for kt in sm["k_tops"]:
            sc, mc = _select_cluster_side(int(kt), d, m_tgt, effective_side_mode)
            sides_c.append(sc)
            ms_c.append(mc)
            if sc == "top":
                n_top_clusters += 1

        all_minor = all(s == "minor" for s in sides_c)
        if rank_policy == "uniform_min" and all_minor:
            m_unif = max(1, min(ms_c))
            ms_c = [m_unif] * k_eff
        uniform_m = len(set(ms_c)) == 1
        c_key = (s_idx, "local", int(sm["K_requested"]), k_eff)

        if all_minor and uniform_m:
            # Fast batched path: all clusters share (K, D, m)
            m_s = ms_c[0]
            cols_per_scale.append(m_s)
            u_true = sm["eigvecs"][:, :, d - m_s : d].contiguous()
            q_dev, basis_bytes, q_meta = quantize_bases_gptq(
                u_true, sm["covs"], sm["counts"], cache, c_key,
                bits=bits, sides=sides_c, ortho_mode=ortho_mode,
            )
            e_post_c = torch.tensor(q_meta["per_cluster_e_post"], dtype=torch.float64)
            cluster_e_dev = None
            ppca_pack: dict[str, Any] = {
                "ppca_alpha": None,
                "ppca_w_scalar": None,
                "ppca_w_cols": None,
                "ppca_b": None,
            }

            if is_ppca_family:
                if is_fp32:
                    raw_fp32_bytes += q_meta["raw_basis_bytes"]
                else:
                    payload.extend(basis_bytes)
                q_cpu_list = [q_dev[c_i].detach().cpu() for c_i in range(k_eff)]
                ppca_pack, ppca_bytes, ppca_fp32_b = _serialize_ppca_head_params(
                    sm, q_cpu_list, score_mode=score_mode, ppca_damp=ppca_damp, is_fp32=is_fp32, dev=dev
                )
                if is_fp32:
                    raw_fp32_bytes += ppca_fp32_b
                else:
                    payload.extend(ppca_bytes)
                mu_full = ppca_pack["mu_full"]
                mu_proj = torch.einsum("kdm,kd->km", q_dev.double(), mu_full.double()).float()
                if ppca_pack["ppca_w_cols"] is not None:
                    ppca_pack["ppca_w_cols_mat"] = torch.stack(ppca_pack["ppca_w_cols"], dim=0)
                else:
                    ppca_pack["ppca_w_cols_mat"] = None
            else:
                if cluster_norm == "div_energy":
                    med_e = float(torch.median(e_post_c).item())
                    e_norm_f64 = (e_post_c + max(0.1 * med_e, 1e-6)).clamp_min(1e-4)
                    if is_fp32:
                        cluster_e_dev = e_norm_f64.float().to(dev)
                        raw_fp32_bytes += k_eff * 4
                    else:
                        e_cpu, e_bytes = _encode_fp16_roundtrip(e_norm_f64)
                        payload.extend(e_bytes)
                        cluster_e_dev = e_cpu.clamp_min(1e-4).to(dev)

                if is_fp32:
                    raw_fp32_bytes += q_meta["raw_basis_bytes"]
                    if use_proj_mean:
                        mu_proj = torch.einsum("kdm,kd->km", q_dev.double(), sm["mu"].to(dev)).float()
                        mu_full = None
                        raw_fp32_bytes += k_eff * m_s * 4
                    else:
                        mu_proj = None
                        mu_full = sm["mu"].float().to(dev)
                        raw_fp32_bytes += k_eff * d * 4
                else:
                    payload.extend(basis_bytes)
                    if use_proj_mean:
                        mu_proj_f64 = torch.einsum("kdm,kd->km", q_dev.double().cpu(), sm["mu"])
                        mu_proj_cpu, mu_bytes = _encode_fp16_roundtrip(mu_proj_f64)
                        payload.extend(mu_bytes)
                        mu_proj = mu_proj_cpu.to(dev)
                        mu_full = None
                    else:
                        mu_full_cpu, mu_bytes = _encode_fp16_roundtrip(sm["mu"])
                        payload.extend(mu_bytes)
                        mu_full = mu_full_cpu.to(dev)
                        mu_proj = None
                ppca_pack["ppca_w_cols_mat"] = None

            if score_mode in ("ppca_nll", "ppca_maha", "ppca_specw", "ppca_specw_nll"):
                e_scale_raw = 1.0
            elif cluster_norm == "div_m" or score_mode in ("bounded_divm", "top2_divm"):
                e_scale_raw = float(q_meta["scale_e_post"]) / float(max(m_s, 1))
            elif cluster_norm == "div_energy" and cluster_e_dev is not None:
                n_w_c = sm["counts"] / sm["counts"].sum().clamp_min(1.0)
                e_scale_raw = float((n_w_c * (e_post_c / cluster_e_dev.double().cpu())).sum().item())
            else:
                e_scale_raw = float(q_meta["scale_e_post"])
            e_scale_16 = np.float16(max(e_scale_raw, 1e-4))
            actual_header += struct.pack("<HHHH", s_idx, k_eff, m_s, int(e_scale_16.view(np.uint16)))
            heads.append({
                "kind": "local_batched",
                "scale_idx": s_idx,
                "K": k_eff,
                "D": d,
                "m": m_s,
                "side": "minor",
                "cluster_norm": cluster_norm,
                "score_mode": score_mode,
                "bound_beta": float(bound_beta),
                "top_k_gate": int(top_k_gate),
                "Q": q_dev,                      # (K, D, m) fp32 on dev
                "mu_proj": mu_proj,              # (K, m) fp32 on dev or None
                "mu_full": mu_full,              # (K, D) fp32 on dev or None
                "ppca_alpha": ppca_pack["ppca_alpha"],
                "ppca_w_scalar": ppca_pack["ppca_w_scalar"],
                "ppca_w_cols_mat": ppca_pack["ppca_w_cols_mat"],
                "ppca_b": ppca_pack["ppca_b"],
                "cluster_e_scales": cluster_e_dev,  # (K,) fp32 on dev or None
                "e_scale": max(float(e_scale_16.astype(np.float32)), 1e-4),
            })
            tot_enc_ms += q_meta["encode_ms"]
            tot_load_ms += q_meta["load_ms"]
            max_delta = max(max_delta, q_meta["delta_spec_norm"])
            min_sigma = min(min_sigma, q_meta["min_sigma_min"])
            max_ortho = max(max_ortho, q_meta["orthonorm_fro_err"])
            ratios.append(q_meta["build_energy_ratio"])
            dlt1_fracs.append(q_meta["prop1_delta_lt_1_frac"])
            pass_fracs.append(q_meta["prop1_bound_pass_frac"])
            all_holds = min(all_holds, q_meta["prop1_bound_holds"])
        else:
            # Per-cluster path (when clusters have mixed sides or variable ranks)
            cols_per_scale.append(int(round(float(np.mean(ms_c)))))
            clusters_out = []
            raw_e_list: list[float] = []
            q_cpu_list_m: list[torch.Tensor] = []
            for c_i in range(k_eff):
                s_c = sides_c[c_i]
                m_c = ms_c[c_i]
                if s_c == "top":
                    u_c = sm["eigvecs"][c_i : c_i + 1, :, :m_c].contiguous()
                else:
                    u_c = sm["eigvecs"][c_i : c_i + 1, :, d - m_c : d].contiguous()
                sub_key = (s_idx, "local_single", int(sm["K_requested"]), c_i)
                q_c, b_c, qm_c = quantize_bases_gptq(
                    u_c, sm["covs"][c_i : c_i + 1], sm["counts"][c_i : c_i + 1],
                    cache, sub_key, bits=bits, sides=[s_c], ortho_mode=ortho_mode,
                )
                q_mat_c = q_c[0]  # (D, m_c)
                q_cpu_list_m.append(q_mat_c.detach().cpu())
                if is_ppca_family:
                    if is_fp32:
                        raw_fp32_bytes += qm_c["raw_basis_bytes"]
                    else:
                        payload.extend(b_c)
                    mu_p_c = None
                    mu_f_c = None
                else:
                    use_pm_c = use_proj_mean and (s_c == "minor")
                    if is_fp32:
                        raw_fp32_bytes += qm_c["raw_basis_bytes"]
                        if use_pm_c:
                            mu_p_c = (q_mat_c.double().T @ sm["mu"][c_i].to(dev)).float()
                            mu_f_c = None
                            raw_fp32_bytes += m_c * 4
                        else:
                            mu_p_c = None
                            mu_f_c = sm["mu"][c_i].float().to(dev)
                            raw_fp32_bytes += d * 4
                    else:
                        payload.extend(b_c)
                        if use_pm_c:
                            mu_p_f64 = q_mat_c.double().cpu().T @ sm["mu"][c_i]
                            mu_p_cpu, m_b = _encode_fp16_roundtrip(mu_p_f64)
                            payload.extend(m_b)
                            mu_p_c = mu_p_cpu.to(dev)
                            mu_f_c = None
                        else:
                            mu_f_cpu, m_b = _encode_fp16_roundtrip(sm["mu"][c_i])
                            payload.extend(m_b)
                            mu_f_c = mu_f_cpu.to(dev)
                            mu_p_c = None

                # For top-PCA cluster, residual energy is tr(Sigma_c) - tr(Q_top^T Sigma_c Q_top)
                if s_c == "top":
                    tot_tr = float(torch.trace(sm["covs"][c_i]).item())
                    e_res_c = max(tot_tr - float(qm_c["scale_e_post"]), 1e-6)
                else:
                    e_res_c = float(qm_c["scale_e_post"])
                raw_e_list.append(e_res_c)

                clusters_out.append({
                    "side": s_c,
                    "m": m_c,
                    "Q": q_mat_c,
                    "mu_proj": mu_p_c,
                    "mu_full": mu_f_c,
                    "w_col": None,
                    "e_scale_norm": 1.0,
                })
                tot_enc_ms += qm_c["encode_ms"]
                tot_load_ms += qm_c["load_ms"]
                max_delta = max(max_delta, qm_c["delta_spec_norm"])
                min_sigma = min(min_sigma, qm_c["min_sigma_min"])
                max_ortho = max(max_ortho, qm_c["orthonorm_fro_err"])
                ratios.append(qm_c["build_energy_ratio"])
                dlt1_fracs.append(qm_c["prop1_delta_lt_1_frac"])
                pass_fracs.append(qm_c["prop1_bound_pass_frac"])
                all_holds = min(all_holds, qm_c["prop1_bound_holds"])

            ppca_pack_m: dict[str, Any] = {
                "mu_full": None,
                "ppca_alpha": None,
                "ppca_w_scalar": None,
                "ppca_w_cols": None,
                "ppca_b": None,
            }
            if is_ppca_family:
                ppca_pack_m, ppca_bytes_m, ppca_fp32_bm = _serialize_ppca_head_params(
                    sm, q_cpu_list_m, score_mode=score_mode, ppca_damp=ppca_damp, is_fp32=is_fp32, dev=dev
                )
                if is_fp32:
                    raw_fp32_bytes += ppca_fp32_bm
                else:
                    payload.extend(ppca_bytes_m)
                mu_full_m = ppca_pack_m["mu_full"]
                for c_i, cl in enumerate(clusters_out):
                    cl["mu_proj"] = (cl["Q"].double().T @ mu_full_m[c_i].double()).float()
                    if ppca_pack_m["ppca_w_cols"] is not None:
                        cl["w_col"] = ppca_pack_m["ppca_w_cols"][c_i]
            else:
                e_post_c = torch.tensor(raw_e_list, dtype=torch.float64)
                if cluster_norm == "div_energy":
                    med_e = float(torch.median(e_post_c).item())
                    e_norm_f64 = (e_post_c + max(0.1 * med_e, 1e-6)).clamp_min(1e-4)
                    if is_fp32:
                        e_vals = e_norm_f64.float().tolist()
                        raw_fp32_bytes += k_eff * 4
                    else:
                        e_cpu, e_bytes = _encode_fp16_roundtrip(e_norm_f64)
                        payload.extend(e_bytes)
                        e_vals = e_cpu.clamp_min(1e-4).tolist()
                    for cl, ev_c in zip(clusters_out, e_vals):
                        cl["e_scale_norm"] = float(ev_c)

            if score_mode in ("ppca_nll", "ppca_maha", "ppca_specw", "ppca_specw_nll"):
                e_scale_val = 1.0
            else:
                scale_e_num, scale_e_den = 0.0, 0.0
                for c_i, cl in enumerate(clusters_out):
                    cnt_ci = float(sm["counts"][c_i].item())
                    e_ci = raw_e_list[c_i]
                    if cluster_norm == "div_m" or score_mode in ("bounded_divm", "top2_divm"):
                        dim_eff = cl["m"] if cl["side"] == "minor" else max(d - cl["m"], 1)
                        e_ci = e_ci / float(max(dim_eff, 1))
                    elif cluster_norm == "div_energy":
                        e_ci = e_ci / float(cl["e_scale_norm"])
                    scale_e_num += cnt_ci * e_ci
                    scale_e_den += cnt_ci
                e_scale_val = scale_e_num / max(scale_e_den, 1.0)
            e_scale_16 = np.float16(max(e_scale_val, 1e-4))
            actual_header += struct.pack("<HHHH", s_idx, k_eff, cols_per_scale[-1], int(e_scale_16.view(np.uint16)))
            heads.append({
                "kind": "local_mixed",
                "scale_idx": s_idx,
                "K": k_eff,
                "D": d,
                "m": cols_per_scale[-1],
                "cluster_norm": cluster_norm,
                "score_mode": score_mode,
                "bound_beta": float(bound_beta),
                "top_k_gate": int(top_k_gate),
                "mu_full": ppca_pack_m["mu_full"],
                "ppca_alpha": ppca_pack_m["ppca_alpha"],
                "ppca_w_scalar": ppca_pack_m["ppca_w_scalar"],
                "ppca_b": ppca_pack_m["ppca_b"],
                "clusters": clusters_out,
                "e_scale": max(float(e_scale_16.astype(np.float32)), 1e-4),
            })

    if is_fp32:
        raw_bytes = raw_fp32_bytes
    else:
        assert len(actual_header) <= header_reserve, f"Header {len(actual_header)} > {header_reserve}"
        raw_bytes = header_reserve + len(payload)
        if budget_bytes is not None:
            assert raw_bytes <= budget_bytes, f"Local bank overflow: {raw_bytes} B > {budget_bytes} B"

    sw = tuple(float(w) for w in scale_weights) if scale_weights is not None else _default_scale_weights(n_s)
    bank = {
        "family": "global" if all(k == 1 for k in ks_tuple) else "local",
        "heads": heads,
        "combine": combine,
        "fusion": fusion,
        "cluster_norm": cluster_norm,
        "rank_policy": rank_policy,
        "score_mode": score_mode,
        "scale_weights": sw,
        "soft_temp": float(soft_temp),
    }
    meta = {
        "raw_bytes": int(raw_bytes),
        "kib": round(raw_bytes / 1024.0, 2),
        "cols_per_scale": cols_per_scale,
        "k_effs": k_effs,
        "k_top_frac": round(float(np.mean(k_top_fracs)), 4),
        "n_top_clusters": n_top_clusters,
        "n_total_clusters": n_total_clusters,
        "delta_spec_norm": round(max_delta, 5),
        "min_sigma_min": round(min_sigma, 5),
        "orthonorm_fro_err": round(max_ortho, 6),
        "build_energy_ratio": round(float(np.mean(ratios)), 4),
        "prop1_delta_lt_1_frac": round(float(np.mean(dlt1_fracs)), 4),
        "prop1_bound_pass_frac": round(float(np.mean(pass_fracs)), 4),
        "prop1_bound_holds": int(all_holds),
        "encode_ms": round(tot_enc_ms, 3),
        "load_ms": round(tot_load_ms, 3),
    }
    return bank, meta


@torch.no_grad()
def encode_shared_bank(
    scale_fits: list[dict[str, Any]],
    *,
    ks: Sequence[int] | int = 16,
    bits: int = 4,
    budget_kib: float | None = 64.0,
    weighted: bool = False,
    combine: str = "min",
    fusion: str = "fuse_raw",
    scale_weights: Sequence[float] | None = None,
    budget_splits: Sequence[float] | None = None,
    soft_temp: float = 0.5,
    caches: list[SimpleCholeskyCache] | None = None,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Encode a Shared-K or Shared-W bank: 1 shared basis Q from Sigma_within + K projected centroids."""
    dev = torch.device(device)
    n_s = len(scale_fits)
    ks_tuple = tuple([int(ks)] * n_s) if isinstance(ks, int) else tuple(int(k) for k in ks)
    if len(ks_tuple) != n_s:
        raise ValueError(f"len(ks)={len(ks_tuple)} != len(scale_fits)={n_s}")

    scale_models = [sf["by_k"][k] for sf, k in zip(scale_fits, ks_tuple)]
    if caches is None:
        caches = [SimpleCholeskyCache(int(sm["D"]), dev) for sm in scale_models]

    is_fp32 = bits == 32
    header_reserve = 0 if is_fp32 else SIMPLE_BANK_HEADER_BYTES
    budget_bytes = None if (budget_kib is None or is_fp32) else int(round(float(budget_kib) * 1024.0))

    if weighted:
        # Shared-W can exploit directions beyond the strict 99% within-tail that are quiet in specific clusters
        caps = [
            min(int(sm["D"]) - 1, max(int(sm["D"]) - int(sm["within_k_top"]), int(sm["D"]) // 2))
            for sm in scale_models
        ]
    else:
        caps = [max(1, int(sm["D"]) - int(sm["within_k_top"])) for sm in scale_models]
    if budget_bytes is None:
        ms = list(caps)
    else:
        fixed = [0] * n_s
        cpc = [
            bytes_per_col(int(sm["D"]), bits) + int(sm["K"]) * (4 if weighted else 2)
            for sm in scale_models
        ]
        ms = _allocate_cols_multiscale(budget_bytes - header_reserve, fixed, cpc, caps, budget_splits)

    actual_header = struct.pack(
        "<4sBBBBf",
        b"SHQ1",
        n_s,
        bits,
        1 if weighted else 0,
        1 if combine == "soft" else 0,
        float(budget_kib or 0.0),
    )
    payload = bytearray()
    heads: list[dict[str, Any]] = []

    raw_fp32_bytes = 0
    tot_enc_ms, tot_load_ms = 0.0, 0.0
    max_delta, min_sigma, max_ortho = 0.0, 1.0, 0.0
    ratios, dlt1_fracs, pass_fracs = [], [], []
    all_holds = 1
    k_effs = []
    k_top_fracs = []

    for s_idx, (sm, cache, m_s) in enumerate(zip(scale_models, caches, ms)):
        k_eff = int(sm["K"])
        d = int(sm["D"])
        k_effs.append(k_eff)
        k_top_fracs.append(float(sm["within_k_top"]) / float(d))

        u_true = sm["within_evecs"][None, :, d - m_s : d].contiguous()  # (1, D, m_s)
        cov_w = sm["cov_within"][None, :, :]
        cnt_tot = torch.tensor([float(sm["n_tokens"])], dtype=torch.float64)
        c_key = (s_idx, "within", int(sm["K_requested"]), k_eff)

        q_dev_1, basis_bytes, q_meta = quantize_bases_gptq(
            u_true, cov_w, cnt_tot, cache, c_key, bits=bits, sides=["minor"]
        )
        q_mat = q_dev_1[0]  # (D, m_s) fp32 on dev
        q_f64_cpu = q_mat.double().cpu()

        # Projected centroids mu_tilde = mu @ Q -> (K, m_s)
        mu_tilde_f64 = sm["mu"] @ q_f64_cpu

        # Optional per-cluster normalized inverse-variance weights w_{c,j}
        weights_dev = None
        e_scale_raw = q_meta["scale_e_post"]
        if weighted:
            # v_{c,j} = q_j^T Sigma_c^pop q_j -> (K, m_s)
            cq = torch.matmul(sm["covs_pop"], q_f64_cpu[None, :, :])  # (K, D, m_s)
            var_cj = (q_f64_cpu[None, :, :] * cq).sum(dim=1).clamp_min(0.0)  # (K, m_s)
            eps = 0.1 * float(torch.median(var_cj).item()) + 1e-8
            inv_v = 1.0 / (var_cj + eps)
            w_f64 = inv_v / inv_v.sum(dim=1, keepdim=True).clamp_min(1e-12)
            # Expected weighted normal energy per token: sum_c (n_c/N) sum_j w_{c,j} v_{c,j}
            n_w_c = sm["counts"] / sm["counts"].sum().clamp_min(1.0)
            e_scale_raw = float((n_w_c * (w_f64 * var_cj).sum(dim=1)).sum().item())
            if is_fp32:
                weights_dev = w_f64.float().to(dev)
                raw_fp32_bytes += k_eff * m_s * 4
            else:
                w_cpu, w_bytes = _encode_fp16_roundtrip(w_f64)
                payload.extend(w_bytes)
                weights_dev = w_cpu.to(dev)

        if is_fp32:
            raw_fp32_bytes += q_meta["raw_basis_bytes"] + k_eff * m_s * 4
            mu_tilde_dev = mu_tilde_f64.float().to(dev)
        else:
            payload.extend(basis_bytes)
            mu_cpu, mu_bytes = _encode_fp16_roundtrip(mu_tilde_f64)
            payload.extend(mu_bytes)
            mu_tilde_dev = mu_cpu.to(dev)

        e_scale_16 = np.float16(max(e_scale_raw, 1e-3))
        actual_header += struct.pack("<HHHH", s_idx, k_eff, m_s, int(e_scale_16.view(np.uint16)))
        heads.append({
            "kind": "shared",
            "scale_idx": s_idx,
            "K": k_eff,
            "D": d,
            "m": m_s,
            "Q": q_mat,                 # (D, m_s) fp32 on dev
            "mu_proj": mu_tilde_dev,    # (K, m_s) fp32 on dev
            "weights": weights_dev,     # (K, m_s) fp32 on dev or None
            "e_scale": max(float(e_scale_16.astype(np.float32)), 1e-3),
        })
        tot_enc_ms += q_meta["encode_ms"]
        tot_load_ms += q_meta["load_ms"]
        max_delta = max(max_delta, q_meta["delta_spec_norm"])
        min_sigma = min(min_sigma, q_meta["min_sigma_min"])
        max_ortho = max(max_ortho, q_meta["orthonorm_fro_err"])
        ratios.append(q_meta["build_energy_ratio"])
        dlt1_fracs.append(q_meta["prop1_delta_lt_1_frac"])
        pass_fracs.append(q_meta["prop1_bound_pass_frac"])
        all_holds = min(all_holds, q_meta["prop1_bound_holds"])

    if is_fp32:
        raw_bytes = raw_fp32_bytes
    else:
        assert len(actual_header) <= header_reserve, f"Header {len(actual_header)} > {header_reserve}"
        raw_bytes = header_reserve + len(payload)
        if budget_bytes is not None:
            assert raw_bytes <= budget_bytes, f"Shared bank overflow: {raw_bytes} B > {budget_bytes} B"

    sw = tuple(float(w) for w in scale_weights) if scale_weights is not None else _default_scale_weights(n_s)
    bank = {
        "family": "shared_w" if weighted else "shared_k",
        "heads": heads,
        "combine": combine,
        "fusion": fusion,
        "scale_weights": sw,
        "soft_temp": float(soft_temp),
    }
    meta = {
        "raw_bytes": int(raw_bytes),
        "kib": round(raw_bytes / 1024.0, 2),
        "cols_per_scale": list(ms),
        "k_effs": k_effs,
        "k_top_frac": round(float(np.mean(k_top_fracs)), 4),
        "n_top_clusters": 0,
        "n_total_clusters": int(sum(k_effs)),
        "delta_spec_norm": round(max_delta, 5),
        "min_sigma_min": round(min_sigma, 5),
        "orthonorm_fro_err": round(max_ortho, 6),
        "build_energy_ratio": round(float(np.mean(ratios)), 4),
        "prop1_delta_lt_1_frac": round(float(np.mean(dlt1_fracs)), 4),
        "prop1_bound_pass_frac": round(float(np.mean(pass_fracs)), 4),
        "prop1_bound_holds": int(all_holds),
        "encode_ms": round(tot_enc_ms, 3),
        "load_ms": round(tot_load_ms, 3),
    }
    return bank, meta


# ==============================================================================
# 5. Fast Vectorized 1/2/3-Scale Scoring (`min` / `soft`, `fuse_raw` / `fuse_divm`)
# ==============================================================================
def _combine_cluster_scores(
    scores_nk: torch.Tensor,
    combine: str,
    tau: float,
    *,
    d_scale: float = 1.0,
) -> torch.Tensor:
    """Combine (N_tok, K) cluster anomaly scores via 'min', 'soft', or exact Gaussian mixture 'lse'."""
    if scores_nk.shape[1] == 1 or combine == "min":
        return scores_nk.amin(dim=1)
    if combine == "lse":
        # scores_nk holds (-2/D) * log(pi_c N(x|mu_c, Sigma_c)) + const -> exact mixture NLL (-2/D) log p(x)
        d_eff = max(float(d_scale), 1.0)
        return (-2.0 / d_eff) * torch.logsumexp(-0.5 * d_eff * scores_nk, dim=1)
    if combine == "soft":
        t_eff = max(float(tau), 1e-6)
        # Shift by per-token min for numerical stability in softmax
        s_min = scores_nk.amin(dim=1, keepdim=True)
        alpha = torch.softmax(-(scores_nk - s_min) / t_eff, dim=1)
        return (alpha * scores_nk).sum(dim=1)
    raise ValueError(f"Unsupported combine={combine!r}")


def _score_ppca_family_chunk(
    x: torch.Tensor,
    head: dict[str, Any],
    *,
    dim: int,
    combine: str,
    tau: float,
    q_flat: torch.Tensor | None,
    mu_f_sq: torch.Tensor,
    m_vec: torch.Tensor,
) -> torch.Tensor:
    """Vectorized Complement-PPCA / Bounded / Top-k centroid-gated scoring for one token chunk."""
    score_mode = head["score_mode"]
    k = int(head["K"])
    mu_f = head["mu_full"]  # (K, D)
    dist2_nk = (x.square().sum(dim=1, keepdim=True) + mu_f_sq - 2.0 * (x @ mu_f.T)).clamp_min(0.0)

    if head["kind"] == "local_batched":
        m = int(head["m"])
        mu_p = head["mu_proj"]  # (K, m)
        assert q_flat is not None
        proj = (x @ q_flat).reshape(-1, k, m)
        diff_sq = (proj - mu_p[None, :, :]).square()
        if score_mode in ("ppca_specw", "ppca_specw_nll"):
            comp_nk = (diff_sq * head["ppca_w_cols_mat"][None, :, :]).sum(dim=-1)
        else:
            comp_nk = diff_sq.sum(dim=-1)
    else:
        cols = []
        for cl in head["clusters"]:
            diff_sq = (x @ cl["Q"] - cl["mu_proj"]).square()
            if score_mode in ("ppca_specw", "ppca_specw_nll"):
                cols.append((diff_sq * cl["w_col"][None, :]).sum(dim=-1))
            else:
                cols.append(diff_sq.sum(dim=-1))
        comp_nk = torch.stack(cols, dim=1)

    if score_mode == "ppca_nll":
        s_nk = (
            head["ppca_alpha"][None, :] * dist2_nk
            + head["ppca_w_scalar"][None, :] * comp_nk
            + head["ppca_b"][None, :]
        ) / float(dim)
        return _combine_cluster_scores(s_nk, combine, tau, d_scale=float(dim))

    if score_mode == "ppca_maha":
        s_nk = (
            head["ppca_alpha"][None, :] * dist2_nk
            + head["ppca_w_scalar"][None, :] * comp_nk
        ) / float(dim)
        return _combine_cluster_scores(s_nk, combine, tau, d_scale=float(dim))

    if score_mode == "ppca_specw":
        s_nk = (head["ppca_alpha"][None, :] * dist2_nk + comp_nk) / float(dim)
        return _combine_cluster_scores(s_nk, combine, tau, d_scale=float(dim))

    if score_mode == "ppca_specw_nll":
        s_nk = (
            head["ppca_alpha"][None, :] * dist2_nk
            + comp_nk
            + head["ppca_b"][None, :]
        ) / float(dim)
        return _combine_cluster_scores(s_nk, combine, tau, d_scale=float(dim))

    if score_mode == "bounded_divm":
        comp_divm = comp_nk / m_vec[None, :]
        beta = float(head.get("bound_beta", 0.25))
        s_nk = comp_divm + beta * (head["ppca_alpha"][None, :] * dist2_nk / float(dim))
        return _combine_cluster_scores(s_nk, combine, tau, d_scale=float(dim))

    if score_mode == "top2_divm":
        comp_divm = comp_nk / m_vec[None, :]
        tk = min(int(head.get("top_k_gate", 2)), k)
        if tk < k:
            top_idx = dist2_nk.topk(k=tk, dim=1, largest=False).indices
            s_gated = torch.gather(comp_divm, dim=1, index=top_idx)
            return _combine_cluster_scores(s_gated, combine, tau, d_scale=float(dim))
        return _combine_cluster_scores(comp_divm, combine, tau, d_scale=float(dim))

    raise ValueError(f"Unsupported score_mode={score_mode!r}")


@torch.no_grad()
def score_simple_head(
    tokens: torch.Tensor,
    head: dict[str, Any],
    device: torch.device,
    *,
    combine: str = "min",
    soft_temp: float = 0.5,
    batch_size: int = 16,
) -> torch.Tensor:
    """Score one scale's tokens (N, P, D) -> raw anomaly map (N, H_p, W_p) on device."""
    n_imgs, n_patches, dim = int(tokens.shape[0]), int(tokens.shape[1]), int(tokens.shape[2])
    side_p = int(round(math.sqrt(n_patches)))
    if side_p * side_p != n_patches:
        raise ValueError(f"Non-square patch grid: {n_patches}")

    kind = head["kind"]
    score_mode = head.get("score_mode", "residual")
    tau = float(soft_temp) * float(head["e_scale"])
    out_chunks = []
    max_tok_step = 8192

    # Precompute loop invariants for fast PPCA/bounded scoring
    q_flat_ppca: torch.Tensor | None = None
    mu_f_sq_ppca: torch.Tensor | None = None
    m_vec_ppca: torch.Tensor | None = None
    if score_mode != "residual" and kind in ("local_batched", "local_mixed"):
        mu_f_sq_ppca = head["mu_full"].square().sum(dim=1)[None, :]
        if kind == "local_batched":
            k_h, m_h = int(head["K"]), int(head["m"])
            q_flat_ppca = head["Q"].permute(1, 0, 2).reshape(dim, k_h * m_h)
            m_vec_ppca = torch.full((k_h,), float(max(m_h, 1)), dtype=torch.float32, device=device)
        else:
            m_vec_ppca = torch.tensor(
                [float(max(int(cl["m"]), 1)) for cl in head["clusters"]],
                dtype=torch.float32,
                device=device,
            )

    for start in range(0, n_imgs, batch_size):
        x_all = tokens[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
        err_parts = []
        for t0 in range(0, int(x_all.shape[0]), max_tok_step):
            x = x_all[t0 : t0 + max_tok_step]
            if score_mode != "residual" and kind in ("local_batched", "local_mixed"):
                assert mu_f_sq_ppca is not None and m_vec_ppca is not None
                err_t = _score_ppca_family_chunk(
                    x,
                    head,
                    dim=dim,
                    combine=combine,
                    tau=tau,
                    q_flat=q_flat_ppca,
                    mu_f_sq=mu_f_sq_ppca,
                    m_vec=m_vec_ppca,
                )
            elif kind == "shared":
                y = x @ head["Q"]  # (N_tok, m)
                mu_p = head["mu_proj"]  # (K, m)
                w_mat = head["weights"]  # (K, m) or None
                diff = y[:, None, :] - mu_p[None, :, :]
                if w_mat is None:
                    s_nk = diff.square().sum(dim=-1)
                else:
                    s_nk = (diff.square() * w_mat[None, :, :]).sum(dim=-1)
                err_t = _combine_cluster_scores(s_nk, combine, tau)
            elif kind == "local_batched":
                k = int(head["K"])
                m = int(head["m"])
                c_norm = head.get("cluster_norm", "none")
                q_mat = head["Q"]          # (K, D, m)
                mu_p = head["mu_proj"]     # (K, m) or None
                mu_f = head["mu_full"]     # (K, D) or None
                if k == 1:
                    if mu_p is not None:
                        err_t = (x @ q_mat[0] - mu_p[0]).square().sum(dim=-1)
                    else:
                        err_t = ((x - mu_f[0]) @ q_mat[0]).square().sum(dim=-1)
                    if c_norm == "div_m":
                        err_t = err_t / float(max(m, 1))
                    elif c_norm == "div_energy" and head.get("cluster_e_scales") is not None:
                        err_t = err_t / head["cluster_e_scales"][0]
                else:
                    if mu_p is not None:
                        q_flat = q_mat.permute(1, 0, 2).reshape(dim, k * m)
                        proj = (x @ q_flat).reshape(-1, k, m)
                        s_nk = (proj - mu_p[None, :, :]).square().sum(dim=-1)
                    else:
                        cols = [((x - mu_f[c]) @ q_mat[c]).square().sum(dim=-1) for c in range(k)]
                        s_nk = torch.stack(cols, dim=1)
                    if c_norm == "div_m":
                        s_nk = s_nk / float(max(m, 1))
                    elif c_norm == "div_energy" and head.get("cluster_e_scales") is not None:
                        s_nk = s_nk / head["cluster_e_scales"][None, :]
                    err_t = _combine_cluster_scores(s_nk, combine, tau)
            elif kind == "local_mixed":
                c_norm = head.get("cluster_norm", "none")
                cols = []
                for cl in head["clusters"]:
                    q_c = cl["Q"]
                    if cl["side"] == "minor":
                        if cl["mu_proj"] is not None:
                            r_c = (x @ q_c - cl["mu_proj"]).square().sum(dim=-1)
                        else:
                            r_c = ((x - cl["mu_full"]) @ q_c).square().sum(dim=-1)
                        dim_eff = int(cl["m"])
                    else:
                        z = x - cl["mu_full"]
                        proj = z @ q_c
                        r_c = (z - proj @ q_c.T).square().sum(dim=-1)
                        dim_eff = max(dim - int(cl["m"]), 1)
                    if c_norm == "div_m":
                        r_c = r_c / float(max(dim_eff, 1))
                    elif c_norm == "div_energy":
                        r_c = r_c / float(cl.get("e_scale_norm", 1.0))
                    cols.append(r_c)
                s_nk = torch.stack(cols, dim=1)
                err_t = _combine_cluster_scores(s_nk, combine, tau)
            else:
                raise ValueError(f"Unknown head kind={kind!r}")
            err_parts.append(err_t)

        err = err_parts[0] if len(err_parts) == 1 else torch.cat(err_parts, dim=0)
        out_chunks.append(err.reshape(-1, side_p, side_p))
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def score_simple_local_bank(
    tokens_per_scale: list[torch.Tensor],
    bank: dict[str, Any],
    device: torch.device | str = "cpu",
    *,
    out_size: tuple[int, int] = (256, 256),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    mtop_frac: float = 0.01,
    batch_size: int = 16,
    combine: str | None = None,
    fusion: str | None = None,
    scale_weights: Sequence[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score 1/2/3-scale tokens with an encoded Local/Global/Shared bank -> (scores (N,), maps (N, H, W))."""
    dev = torch.device(device)
    heads = bank["heads"]
    if len(heads) != len(tokens_per_scale):
        raise ValueError(f"Bank has {len(heads)} scales, got {len(tokens_per_scale)} token tensors")

    comb = combine if combine is not None else bank.get("combine", "min")
    fus = fusion if fusion is not None else bank.get("fusion", "fuse_raw")
    sw = tuple(float(w) for w in scale_weights) if scale_weights is not None else tuple(bank["scale_weights"])
    soft_temp = float(bank.get("soft_temp", 0.5))

    fused = None
    e0 = float(heads[0]["e_scale"])
    for tok, head, w in zip(tokens_per_scale, heads, sw, strict=True):
        raw_map = score_simple_head(
            tok, head, dev, combine=comb, soft_temp=soft_temp, batch_size=batch_size
        )
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0 and blur_ksize > 1:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)

        if len(heads) > 1:
            if fus == "fuse_divm":
                # Avoid double-dividing when score_simple_head already normalized per cluster or via PPCA
                if head.get("score_mode", "residual") == "residual" and head.get("cluster_norm", "none") != "div_m":
                    up = up / float(max(int(head["m"]), 1))
            elif fus == "fuse_eq":
                up = (e0 / float(head["e_scale"])) * up
            elif fus == "fuse_raw":
                pass
            else:
                raise ValueError(f"Unsupported fusion={fus!r}")

        fused = (w * up) if fused is None else (fused + w * up)

    assert fused is not None
    scores = mtop1p_score(fused, frac=mtop_frac)
    return scores, fused
