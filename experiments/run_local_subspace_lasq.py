r"""
Unified Single-File Runner for Local-Subspace LASQ-AD (16-256 KiB, 4/3/2-Bit).

Combines the shared mathematical/codec engine, Stage 1 Dev-27 full sweep (87 arms across
15 MVTec AD + 12 VisA classes), Stage 2 Real-IAD 6-shard runner (35 arms across all 30
Real-IAD classes, 5 views pooled), and Stage 3 Real-IAD shard merger & statistical evaluator
into one self-contained script with zero split module files.

Stages:
  1. ``--stage dev27``   : 87-arm full sweep + 4-axis local mechanism ablation on Dev-27
                           (100%-train, full-frame, 256x256, auto-parallel T4x2).
  2. ``--stage realiad`` : 35-arm Real-IAD runner (``--shard 1..6``, ``--categories ...``,
                           or ``--all``; streaming FP16 histogram evaluator, < 5.5 GiB RAM).
  3. ``--stage merge``   : Consolidates Real-IAD shard zips/folders into ``per_class.csv``,
                           ``summary.json``, and ``summary.md`` with parity + paired
                           Wilcoxon/Holm/Bootstrap 95% CI and Multi-Part vs. Smooth breakdown.
  4. ``--self-test`` / ``--smoke-test`` : Fast synthetic CPU/GPU verification of the core
                           codec, Dev-27 arms, Real-IAD arms, and 30-class merge pipeline.

Reproduces ``results/tables/local_subspace_lasq.md`` from ``data/benchmark_100pct/local_subspace_dev27_*``
and ``data/sota_lowmem/local_subspace_realiad_*``.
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
import struct
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter
from typing import Any
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path("/content")
DATA_TMP = Path("/tmp/sc203_dev27_data")
DEV27_WORK_TMP = Path("/tmp/sc203_local_dev27_tmp")
REALIAD_WORK_TMP = Path("/tmp/sc203_local_realiad_tmp")
DEFAULT_OUT_DIR = WORK_ROOT / "local_subspace_lasq"
DEFAULT_OUT_ZIP = WORK_ROOT / "local_subspace_lasq.zip"


# ==============================================================================
# PART 1: Core Local-Subspace LASQ-AD Engine (Codec, Shrinkage, GPTQ, Scoring)
# ==============================================================================
REPO_URLS = (
    "https://github.com/simble2k/lasq-ad.git",
)
DEFAULT_REPO_DIR = Path("/tmp/lasq-ad")

# Exact byte-accounting constants
GLOBAL_SC3B_HEADER_BYTES = 704  # Matches Tier 5 Dev-27 & Real-IAD global parity anchors
LOCAL_HEADER_RESERVE_BYTES = 512  # Flat binary container header reserve for local banks (actual <= 160 B)
S2_GAMMA = 0.01
DEFAULT_SHRINK_N0 = 768.0
DEFAULT_MIN_CLUSTER_SIZE = 64
DEFAULT_KMEANS_SAMPLES = 200_000
DEFAULT_KMEANS_ITERS = 25


# ==============================================================================
# Atomic I/O, Repo & Token Helpers
# ==============================================================================
def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2))


def get_hf_token(override: str = "") -> str | None:
    if override.strip():
        return override.strip()
    for env_k in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        if os.environ.get(env_k):
            return os.environ[env_k]
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    return None


def ensure_deps_and_repo(repo_dir_override: Path | None = None, *, install_deps: bool = True) -> Path:
    local_checkout = Path(__file__).resolve().parents[1]
    if repo_dir_override is not None:
        repo_dir = repo_dir_override
    elif (local_checkout / "lasq_ad" / "features.py").is_file():
        repo_dir = local_checkout
    else:
        repo_dir = DEFAULT_REPO_DIR
    if install_deps and repo_dir_override is None and repo_dir == DEFAULT_REPO_DIR:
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


def model_param_bytes(model: torch.nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


# ==============================================================================
# DCT-II Matrix, Exact Bit Packing, & Mean Vector Codecs
# ==============================================================================
def dct2_matrix_f64(d: int, device: torch.device | str = "cpu") -> torch.Tensor:
    a = torch.arange(d, dtype=torch.float64, device=device)[:, None]
    j = torch.arange(d, dtype=torch.float64, device=device)[None, :]
    t = torch.cos(math.pi * (2.0 * j + 1.0) * a / (2.0 * d))
    scale = torch.full((d, 1), math.sqrt(2.0 / d), dtype=torch.float64, device=device)
    scale[0, 0] = math.sqrt(1.0 / d)
    return scale * t


def bytes_per_col(dim: int, bits: int) -> int:
    """Exact serialized bytes per basis column: packed codes + 1 FP16 scale."""
    return (dim * bits + 7) // 8 + 2


def mean_storage_bytes(k: int, dim: int, mean_mode: str) -> int:
    """Exact serialized bytes for storing K cluster means of dimension D."""
    if k <= 1:
        return 2 * dim  # 1 FP16 mean vector (1,536 B at D=768)
    if mean_mode == "fp16":
        return k * 2 * dim  # K FP16 means (1,536*K B)
    if mean_mode in ("int8_res", "int8_ldct"):
        # 1 FP16 global mean (2*D) + K symmetric INT8 residual vectors (K*D) + K FP16 scales (2*K)
        return 2 * dim + k * (dim + 2)
    raise ValueError(f"Unsupported mean_mode={mean_mode!r}")


def pack_unsigned_nbits(u_codes: np.ndarray, bits: int) -> bytes:
    """Exact bit-level packing for unsigned codes of shape (..., D, m) into contiguous bytes."""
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
    # Transpose to (K, m, D) so each column packs independently into ceil(D*bits/8) bytes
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
        # Pack groups of 8 x 3-bit values into 3 bytes (vectorized)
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
    """Inverse of pack_unsigned_nbits -> returns uint8 array of shape (K, D, m)."""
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


def encode_decode_means(
    mus_f64: torch.Tensor,
    mu_global_f64: torch.Tensor,
    mean_mode: str,
    dct_f64: torch.Tensor,
) -> tuple[torch.Tensor, bytes]:
    """Encode K cluster means (K, D) -> exact serialized bytes + decoded float32 (K, D)."""
    k, d = int(mus_f64.shape[0]), int(mus_f64.shape[1])
    if k == 1 or mean_mode == "fp16":
        mu_f16 = mus_f64.detach().cpu().to(torch.float16).numpy()
        raw = np.ascontiguousarray(mu_f16).tobytes()
        decoded = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).reshape(k, d).copy()).float()
        return decoded, raw

    if mean_mode in ("int8_res", "int8_ldct"):
        mu_bar_16 = mu_global_f64.detach().cpu().to(torch.float16)
        mu_bar_f64 = mu_bar_16.float().double()  # exact decoded global anchor
        res = mus_f64.detach().cpu().double() - mu_bar_f64[None, :]
        if mean_mode == "int8_ldct":
            res_work = res @ dct_f64.detach().cpu().double().T  # (T_D @ res^T)^T
        else:
            res_work = res
        scales_16 = (res_work.abs().amax(dim=1) / 127.0).clamp_min(1e-7).to(torch.float16)
        s_eff = scales_16.float().double()[:, None]
        q_i8 = torch.clamp(torch.round(res_work / s_eff), -127.0, 127.0).to(torch.int8)

        # Pack verbatim bytes & round-trip unpack
        raw = (
            np.ascontiguousarray(mu_bar_16.numpy()).tobytes()
            + np.ascontiguousarray(q_i8.numpy()).tobytes()
            + np.ascontiguousarray(scales_16.numpy()).tobytes()
        )
        expected_len = mean_storage_bytes(k, d, mean_mode)
        assert len(raw) == expected_len, f"Mean bytes {len(raw)} != {expected_len}"

        off0 = 2 * d
        off1 = off0 + k * d
        u_bar = torch.from_numpy(np.frombuffer(raw[:off0], dtype=np.float16).copy()).float().double()
        u_q = torch.from_numpy(np.frombuffer(raw[off0:off1], dtype=np.int8).reshape(k, d).copy()).double()
        u_sc = torch.from_numpy(np.frombuffer(raw[off1:], dtype=np.float16).copy()).float().double()
        rec_work = u_q * u_sc[:, None]
        if mean_mode == "int8_ldct":
            rec_res = rec_work @ dct_f64.detach().cpu().double()  # (T_D^T @ rec_work^T)^T
        else:
            rec_res = rec_work
        decoded = (u_bar[None, :] + rec_res).float()
        return decoded, raw

    raise ValueError(f"Unsupported mean_mode={mean_mode!r}")


# ==============================================================================
# Single-Pass Memmap Train Extraction & Multi-K Local Subspace Fitting
# ==============================================================================
@torch.no_grad()
def _kmeans_pp_euclidean(
    x: torch.Tensor,
    k: int,
    *,
    iters: int = DEFAULT_KMEANS_ITERS,
    seed: int = 0,
) -> torch.Tensor:
    """Euclidean k-means++ matching benchmark/harness/local_subspace.py with NaN guard."""
    n = int(x.shape[0])
    if k >= n:
        return x[:k].clone()
    g = torch.Generator(device=x.device).manual_seed(int(seed))
    first = torch.randint(n, (1,), generator=g, device=x.device)
    c = x[first].clone()
    d2 = (x - c[0:1]).square().sum(dim=1).clamp_min(0.0)
    for _ in range(1, k):
        total = d2.sum()
        if float(total.item()) <= 1e-12:
            idx = torch.randint(n, (1,), generator=g, device=x.device)
        else:
            probs = (d2 / total.clamp_min(1e-12)).clamp_min(0.0)
            idx = torch.multinomial(probs, 1, generator=g)
        new_c = x[idx]
        c = torch.cat([c, new_c], dim=0)
        d2 = torch.minimum(d2, (x - new_c).square().sum(dim=1).clamp_min(0.0))

    for _ in range(iters):
        # Chunked cdist to keep transient VRAM small
        a_chunks = []
        for s0 in range(0, n, 32768):
            a_chunks.append(torch.cdist(x[s0 : s0 + 32768], c).argmin(dim=1))
        a = torch.cat(a_chunks, dim=0)
        cnt = torch.bincount(a, minlength=k).float()
        s_sum = torch.zeros_like(c).index_add_(0, a, x)
        empty = cnt == 0
        c = torch.where(empty[:, None], c, s_sum / cnt.clamp_min(1.0)[:, None])
    return c


def _eigendecomp_cov_f64(cov_f64: torch.Tensor, ev_threshold: float = 0.99) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Exact symmetric eigendecomposition (descending eigenvalues) + k_top at ev_threshold."""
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


@torch.no_grad()
def fit_multiscale_local_models(
    train_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    k_values_per_scale: tuple[tuple[int, ...], tuple[int, ...]],
    tmp_dir: Path,
    batch_size: int = 8,
    workers: int = 4,
    ev_threshold: float = 0.99,
    shrink_n0: float = DEFAULT_SHRINK_N0,
    include_noshrink_ks: tuple[tuple[int, ...], tuple[int, ...]] = ((), ()),
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    n_kmeans: int = DEFAULT_KMEANS_SAMPLES,
    seed: int = 0,
    preextracted_train_tokens: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Single-pass DINOv2-B train extraction -> FP16 disk memmap (deleted before return) ->
    exact global (K=1) + multi-K local subspaces with Empirical-Bayes shrinkage.

    Returns dict:
      - "global_spectra": [sp_392, sp_784] (exact match to OnlineCovAccumulator.finalize)
      - "global_covs": [cov_392_f64_cpu, cov_784_f64_cpu]
      - "local": dict[(scale_idx, K, shrunk_bool)] -> {
            "K": int, "D": int, "mu": Tensor[K, D] f64 CPU,
            "mu_global": Tensor[D] f64 CPU,
            "counts": Tensor[K] f64 CPU,
            "covs": Tensor[K, D, D] f64 CPU,
            "eigvals": Tensor[K, D] f64 CPU,
            "eigvecs": Tensor[K, D, D] f64 CPU,
            "k_tops": list[int],
            "n_dropped_clusters": int,
        }
      - "fit_times_s": dict[str, float]
    """
    from experiments.streaming_pca import OnlineCovAccumulator
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches

    t_start = perf_counter()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_dtype = torch.float16 if device.type == "cuda" else torch.float32

    need_local = [any(k > 1 for k in ks) for ks in k_values_per_scale]
    memmap_paths: list[Path | None] = [None, None]
    memmaps: list[np.memmap | None] = [None, None]
    n_train = len(train_paths) if preextracted_train_tokens is None else int(preextracted_train_tokens[0].shape[0])

    # Deterministic per-image sampling indices for k-means (matches local_subspace.py::_sample)
    rng = np.random.default_rng(int(seed))
    kmeans_samples: list[list[np.ndarray]] = [[], []]
    full_accs: list[OnlineCovAccumulator | None] = [None, None]
    per_img_patches = [784, 3136]
    dim_ref = 0

    try:
        img_cursor = 0
        if preextracted_train_tokens is not None:
            # Used by --self-test with synthetic tensors on CPU/GPU
            per_img_patches = [int(t.shape[1]) for t in preextracted_train_tokens]
            dim_ref = int(preextracted_train_tokens[0].shape[2])
            for s_idx in range(2):
                tok_all = preextracted_train_tokens[s_idx]
                full_accs[s_idx] = OnlineCovAccumulator(dim_ref, device=device)
                full_accs[s_idx].update(tok_all.to(device=device, dtype=in_dtype))
                if need_local[s_idx]:
                    mm_p = tmp_dir / f"train_s{s_idx}_{os.getpid()}.f16"
                    memmap_paths[s_idx] = mm_p
                    mm = np.memmap(mm_p, dtype=np.float16, mode="w+", shape=(n_train, per_img_patches[s_idx], dim_ref))
                    mm[:] = tok_all.detach().cpu().to(torch.float16).numpy()
                    mm.flush()
                    memmaps[s_idx] = mm
                    per = max(1, n_kmeans // max(n_train, 1))
                    for i in range(n_train):
                        p_cnt = per_img_patches[s_idx]
                        idx = np.sort(rng.choice(p_cnt, size=min(per, p_cnt), replace=False))
                        kmeans_samples[s_idx].append(np.asarray(mm[i, idx], dtype=np.float16))
        else:
            for b392, b784 in _iter_batches(train_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
                cur_bs = int(b392.shape[0])
                lv392 = encoder.forward_intermediates(
                    b392.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
                    indices=list(BLOCKS), norm=False, stop_early=True,
                    output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
                )
                tok392 = (sum(t[0].float() for t in lv392) / float(len(BLOCKS))).to(dtype=in_dtype)

                lv784 = encoder.forward_intermediates(
                    b784.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
                    indices=list(BLOCKS), norm=False, stop_early=True,
                    output_fmt="NLC", intermediates_only=True,
                )
                tok784 = (sum(t.float() for t in lv784) / float(len(BLOCKS))).to(dtype=in_dtype)

                for s_idx, tok in enumerate((tok392, tok784)):
                    d_s = int(tok.shape[-1])
                    p_s = int(tok.shape[1])
                    dim_ref = d_s
                    per_img_patches[s_idx] = p_s
                    if full_accs[s_idx] is None:
                        full_accs[s_idx] = OnlineCovAccumulator(d_s, device=device)
                    full_accs[s_idx].update(tok)

                    if need_local[s_idx]:
                        if memmaps[s_idx] is None:
                            mm_p = tmp_dir / f"train_s{s_idx}_{os.getpid()}.f16"
                            memmap_paths[s_idx] = mm_p
                            memmaps[s_idx] = np.memmap(mm_p, dtype=np.float16, mode="w+", shape=(n_train, p_s, d_s))
                        tok_np = tok.detach().cpu().to(torch.float16).numpy()
                        memmaps[s_idx][img_cursor : img_cursor + cur_bs] = tok_np
                        per = max(1, n_kmeans // max(n_train, 1))
                        for b_i in range(cur_bs):
                            idx = np.sort(rng.choice(p_s, size=min(per, p_s), replace=False))
                            kmeans_samples[s_idx].append(tok_np[b_i, idx])

                img_cursor += cur_bs

            for mm in memmaps:
                if mm is not None:
                    mm.flush()

        t_extract = perf_counter() - t_start

        # Finalize exact global K=1 spectra & covariances
        global_spectra: list[Any] = []
        global_covs: list[torch.Tensor] = []
        local_models: dict[tuple[int, int, bool], dict[str, Any]] = {}

        for s_idx in range(2):
            acc = full_accs[s_idx]
            assert acc is not None
            sp, cov_g = acc.finalize(ev_threshold=ev_threshold)
            global_spectra.append(sp)
            cov_g_cpu = cov_g.detach().cpu().double()
            global_covs.append(cov_g_cpu)

            mu_g_cpu = sp.mu.detach().cpu().double()
            ev_g_cpu = sp.evals.detach().cpu().double()
            evec_g_cpu = sp.evecs.detach().cpu().double()
            n_tot_patches = float(n_train * per_img_patches[s_idx])

            # Register K=1 entry directly from global OnlineCovAccumulator (bit-exact parity!)
            local_models[(s_idx, 1, True)] = {
                "K": 1,
                "D": int(mu_g_cpu.numel()),
                "mu": mu_g_cpu[None, :],
                "mu_global": mu_g_cpu,
                "counts": torch.tensor([n_tot_patches], dtype=torch.float64),
                "covs": cov_g_cpu[None, :, :],
                "eigvals": ev_g_cpu[None, :],
                "eigvecs": evec_g_cpu[None, :, :],
                "k_tops": [int(sp.k_top)],
                "n_dropped_clusters": 0,
            }

        t_kmeans_tot = 0.0
        t_cov_tot = 0.0
        t_eigh_tot = 0.0

        # Fit all K > 1 per scale in ONE sequential memmap scan per scale
        for s_idx in range(2):
            ks_local = sorted(set(k for k in k_values_per_scale[s_idx] if k > 1))
            if not ks_local:
                continue
            mm = memmaps[s_idx]
            assert mm is not None
            d = dim_ref
            sample_np = np.concatenate(kmeans_samples[s_idx], axis=0)
            kmeans_samples[s_idx].clear()
            sample_t = torch.from_numpy(np.ascontiguousarray(sample_np, dtype=np.float32)).to(device)
            del sample_np

            # 1) Fit k-means++ for every K on this scale
            t0 = perf_counter()
            cents_by_k: dict[int, torch.Tensor] = {}
            for k in ks_local:
                cents_by_k[k] = _kmeans_pp_euclidean(sample_t, k, iters=DEFAULT_KMEANS_ITERS, seed=seed)
            del sample_t
            if device.type == "cuda":
                torch.cuda.empty_cache()
            t_kmeans_tot += perf_counter() - t0

            # 2) Single sequential memmap pass to accumulate FP64 shifted (s1, s2, cnt) for all K
            t0 = perf_counter()
            s1_by_k = {k: torch.zeros((k, d), dtype=torch.float64, device=device) for k in ks_local}
            s2_by_k = {k: torch.zeros((k, d, d), dtype=torch.float64, device=device) for k in ks_local}
            cnt_by_k = {k: torch.zeros((k,), dtype=torch.float64, device=device) for k in ks_local}

            flat = mm.reshape(-1, d)
            n_flat = int(flat.shape[0])
            chunk_tok = 32768
            for start in range(0, n_flat, chunk_tok):
                x = torch.from_numpy(np.asarray(flat[start : start + chunk_tok], dtype=np.float32)).to(device)
                for k in ks_local:
                    c_k = cents_by_k[k]
                    a = torch.cdist(x, c_k).argmin(dim=1)
                    order = torch.argsort(a)
                    x_ord = x[order]
                    counts = torch.bincount(a, minlength=k)
                    off = 0
                    for j in range(k):
                        cj = int(counts[j].item())
                        if cj == 0:
                            continue
                        xj = x_ord[off : off + cj] - c_k[j]
                        xj_d = xj.double()
                        s1_by_k[k][j] += xj_d.sum(dim=0)
                        s2_by_k[k][j] += xj_d.T @ xj_d
                        cnt_by_k[k][j] += float(cj)
                        off += cj
                del x

            # 3) Hygiene check: if any cluster has cnt < min_cluster_size, drop dead centroids and re-accumulate ONLY that K
            dropped_by_k: dict[int, int] = {}
            for k in ks_local:
                keep_mask = cnt_by_k[k] >= float(min_cluster_size)
                n_keep = int(keep_mask.sum().item())
                if n_keep == 0:
                    # Fallback: keep largest cluster
                    best_j = int(torch.argmax(cnt_by_k[k]).item())
                    keep_mask[best_j] = True
                    n_keep = 1
                n_drop = k - n_keep
                dropped_by_k[k] = n_drop
                if n_drop > 0:
                    c_kept = cents_by_k[k][keep_mask].contiguous()
                    cents_by_k[k] = c_kept
                    s1_new = torch.zeros((n_keep, d), dtype=torch.float64, device=device)
                    s2_new = torch.zeros((n_keep, d, d), dtype=torch.float64, device=device)
                    cnt_new = torch.zeros((n_keep,), dtype=torch.float64, device=device)
                    for start in range(0, n_flat, chunk_tok):
                        x = torch.from_numpy(np.asarray(flat[start : start + chunk_tok], dtype=np.float32)).to(device)
                        a = torch.cdist(x, c_kept).argmin(dim=1)
                        order = torch.argsort(a)
                        x_ord = x[order]
                        counts = torch.bincount(a, minlength=n_keep)
                        off = 0
                        for j in range(n_keep):
                            cj = int(counts[j].item())
                            if cj == 0:
                                continue
                            xj = (x_ord[off : off + cj] - c_kept[j]).double()
                            s1_new[j] += xj.sum(dim=0)
                            s2_new[j] += xj.T @ xj
                            cnt_new[j] += float(cj)
                            off += cj
                        del x
                    s1_by_k[k] = s1_new
                    s2_by_k[k] = s2_new
                    cnt_by_k[k] = cnt_new
            t_cov_tot += perf_counter() - t0

            # 4) Finalize covariances (shrink & optional noshrink) + eigendecomposition on GPU FP64
            t0 = perf_counter()
            cov_g_dev = global_covs[s_idx].to(device=device, dtype=torch.float64)
            mu_g_cpu = global_spectra[s_idx].mu.detach().cpu().double()
            noshrink_set = set(include_noshrink_ks[s_idx])

            for k in ks_local:
                c_k = cents_by_k[k].double()
                k_eff = int(c_k.shape[0])
                cnt_k = cnt_by_k[k]
                m_shift = s1_by_k[k] / cnt_k.clamp_min(1.0)[:, None]
                mus_k = c_k + m_shift

                # Unbiased per-cluster covariance: (S2 - cnt * m_shift m_shift^T) / max(cnt - 1, 1)
                cov_raw = (s2_by_k[k] - cnt_k[:, None, None] * (m_shift[:, :, None] * m_shift[:, None, :])) / (
                    (cnt_k - 1.0).clamp_min(1.0)[:, None, None]
                )
                cov_raw = 0.5 * (cov_raw + cov_raw.transpose(1, 2))

                variants: list[tuple[bool, float]] = [(True, float(shrink_n0))]
                if k in noshrink_set:
                    variants.append((False, 0.0))

                for is_shrunk, n0_val in variants:
                    if n0_val > 0.0:
                        w_loc = (cnt_k / (cnt_k + n0_val))[:, None, None]
                        cov_use = w_loc * cov_raw + (1.0 - w_loc) * cov_g_dev[None, :, :]
                    else:
                        cov_use = cov_raw
                    cov_use = 0.5 * (cov_use + cov_use.transpose(1, 2))

                    eigvals_list, eigvecs_list, k_tops = [], [], []
                    for j in range(k_eff):
                        ev_j, evec_j, kt_j = _eigendecomp_cov_f64(cov_use[j], ev_threshold=ev_threshold)
                        eigvals_list.append(ev_j.cpu())
                        eigvecs_list.append(evec_j.cpu())
                        k_tops.append(kt_j)

                    local_models[(s_idx, k, is_shrunk)] = {
                        "K": k_eff,
                        "K_requested": k,
                        "D": d,
                        "mu": mus_k.detach().cpu().double(),
                        "mu_global": mu_g_cpu,
                        "counts": cnt_k.detach().cpu().double(),
                        "covs": cov_use.detach().cpu().double(),
                        "eigvals": torch.stack(eigvals_list, dim=0),
                        "eigvecs": torch.stack(eigvecs_list, dim=0),
                        "k_tops": k_tops,
                        "n_dropped_clusters": dropped_by_k[k],
                    }

                del s1_by_k[k], s2_by_k[k], cnt_by_k[k], cents_by_k[k]
            del cov_g_dev
            if device.type == "cuda":
                torch.cuda.empty_cache()
            t_eigh_tot += perf_counter() - t0

        return {
            "global_spectra": global_spectra,
            "global_covs": global_covs,
            "local": local_models,
            "fit_times_s": {
                "train_extract_s": round(t_extract, 2),
                "kmeans_s": round(t_kmeans_tot, 2),
                "cov_scan_s": round(t_cov_tot, 2),
                "eigh_s": round(t_eigh_tot, 2),
            },
        }
    finally:
        # Guarantee memmaps are closed and unlinked BEFORE Phase B (test)!
        for s_idx in range(2):
            mm = memmaps[s_idx]
            if mm is not None:
                try:
                    mm._mmap.close()
                except Exception:
                    pass
                memmaps[s_idx] = None
            mp = memmap_paths[s_idx]
            if mp is not None and mp.exists():
                try:
                    mp.unlink()
                except OSError:
                    pass
        gc.collect()


# ==============================================================================
# Cached Float64 Cholesky + Batched GPU/CPU GPTQ (4-bit / 3-bit / 2-bit)
# ==============================================================================
def _cholesky_upper_inv_single_f64(h_p: torch.Tensor) -> torch.Tensor:
    """Compute exact upper-triangular R (float64) such that R^T R = H_p^{-1}."""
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
    raise RuntimeError("Failed float64 Cholesky factorization for GPTQ")


class HessianCholeskyCache:
    """Caches rotated Hessians (H_raw, H_g) and Cholesky inverse factors R_up per (scale, K, shrunk)."""

    def __init__(self, d: int, device: torch.device, gamma: float = S2_GAMMA) -> None:
        self.d = int(d)
        self.device = device
        self.gamma = float(gamma)
        self.dct_dev = dct2_matrix_f64(d, device=device)
        self.dct_cpu = self.dct_dev.cpu()
        self._cache: dict[tuple[int, int, bool], dict[str, torch.Tensor]] = {}

    @torch.no_grad()
    def get(self, key: tuple[int, int, bool], covs_cpu: torch.Tensor) -> dict[str, torch.Tensor]:
        if key in self._cache:
            return self._cache[key]
        k = int(covs_cpu.shape[0])
        d = self.d
        c_dev = covs_cpu.to(device=self.device, dtype=torch.float64)
        c_dev = 0.5 * (c_dev + c_dev.transpose(1, 2))
        # Batched H_raw = T_D C_c T_D^T
        t = self.dct_dev
        h_raw = torch.matmul(torch.matmul(t[None, :, :], c_dev), t.T[None, :, :])
        h_raw = 0.5 * (h_raw + h_raw.transpose(1, 2))

        tr_means = torch.diagonal(c_dev, dim1=1, dim2=2).sum(dim=1) / float(max(d, 1))
        damps = (self.gamma * tr_means).clamp_min(1e-12) if self.gamma > 0.0 else torch.full_like(tr_means, 1e-12)
        h_g = h_raw.clone()
        diag_idx = torch.arange(d, device=self.device)
        h_g[:, diag_idx, diag_idx] += damps[:, None]

        # Deterministic decreasing diag(H_g) permutation (exact tie-break by row index)
        perms = torch.empty((k, d), dtype=torch.long, device=self.device)
        inv_perms = torch.empty((k, d), dtype=torch.long, device=self.device)
        r_ups = torch.empty((k, d, d), dtype=torch.float64, device=self.device)
        diag_cpu = torch.diagonal(h_g, dim1=1, dim2=2).cpu().tolist()
        for c_i in range(k):
            p_list = sorted(range(d), key=lambda i: (-float(diag_cpu[c_i][i]), i))
            p_t = torch.tensor(p_list, dtype=torch.long, device=self.device)
            perms[c_i] = p_t
            inv_perms[c_i] = torch.argsort(p_t)
            h_p = h_g[c_i][p_t][:, p_t]
            r_ups[c_i] = _cholesky_upper_inv_single_f64(h_p)

        # Keep cached matrices on CPU to avoid GPU VRAM accumulation across many K values
        entry = {
            "h_raw_cpu": h_raw.cpu(),
            "h_g_cpu": h_g.cpu(),
            "perms_cpu": perms.cpu(),
            "inv_perms_cpu": inv_perms.cpu(),
            "r_ups_cpu": r_ups.cpu(),
        }
        self._cache[key] = entry
        del c_dev, h_raw, h_g, perms, inv_perms, r_ups
        return entry


def _peak_scales_fp16_batched(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Compute per-column FP16 peak step for w of shape (K, D, m) -> (K, m) fp16."""
    max_abs = w.abs().amax(dim=1)  # (K, m)
    if bits == 4:
        raw = max_abs / 7.0
    elif bits == 3:
        raw = max_abs / 3.0
    elif bits == 2:
        raw = max_abs * (2.0 / 3.0)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return raw.clamp_min(1e-7).to(torch.float16)


def _quantize_step_tensor(x: torch.Tensor, s_eff: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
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


def _dequantize_codes_batched(u_codes: np.ndarray, scales_16: np.ndarray, bits: int) -> torch.Tensor:
    """Exact bit-decoded dequantization: u_codes (K, D, m) uint8, scales_16 (K, m) fp16 -> (K, D, m) f64."""
    u = torch.from_numpy(u_codes.astype(np.float64))
    sc = torch.from_numpy(scales_16.astype(np.float32)).double()[:, None, :]
    if bits == 4:
        return (u - 8.0) * sc
    if bits == 3:
        return (u - 4.0) * sc
    if bits == 2:
        return (u - 1.5) * sc
    raise ValueError(f"Unsupported bits={bits}")


@torch.no_grad()
def quantize_local_bases(
    u_true_cpu: torch.Tensor,
    covs_cpu: torch.Tensor,
    counts_cpu: torch.Tensor,
    hess_cache: HessianCholeskyCache,
    cache_key: tuple[int, int, bool],
    *,
    bits: int,
    solver: str,
) -> tuple[torch.Tensor, bytes, dict[str, Any]]:
    """Quantize K local bases U_m (K, D, m) -> decoded QR-orthonormalized Q (K, D, m) fp32 on device,
    exact packed bytes (codes + FP16 scales), and exact Proposition 1 & energy telemetry."""
    k, d, m = int(u_true_cpu.shape[0]), int(u_true_cpu.shape[1]), int(u_true_cpu.shape[2])
    dev = hess_cache.device
    t_dct = hess_cache.dct_dev

    u_dev = u_true_cpu.to(device=dev, dtype=torch.float64)
    c_dev = covs_cpu.to(device=dev, dtype=torch.float64)

    # Exact unquantized normal energy per cluster: tr(U_m^T C_c U_m)
    cu_exact = torch.matmul(c_dev, u_dev)
    exact_e_vec = (u_dev * cu_exact).sum(dim=(1, 2))  # (K,)

    t_enc0 = perf_counter()
    if solver in ("fp32_oracle", "uncomp_fp32"):
        encode_ms = (perf_counter() - t_enc0) * 1000.0
        t_ld0 = perf_counter()
        q_dev = u_dev.float()
        load_ms = (perf_counter() - t_ld0) * 1000.0
        n_w = counts_cpu.to(device=dev, dtype=torch.float64)
        e_scale = float((n_w * exact_e_vec).sum().item() / max(float(n_w.sum().item()), 1.0))
        return q_dev, b"", {
            "raw_basis_bytes": k * d * m * 4,  # FP32 raw reference
            "obj_h_gamma": 0.0,
            "obj_h_raw": 0.0,
            "delta_spec_norm": 0.0,
            "min_sigma_min": 1.0,
            "orthonorm_fro_err": 0.0,
            "weighted_energy_ratio": 1.0,
            "prop1_delta_lt_1_frac": 1.0,
            "prop1_bound_pass_frac": 1.0,
            "prop1_bound_all_holds": 1,
            "encode_ms": encode_ms,
            "load_ms": load_ms,
            "cluster_e_post": exact_e_vec.float().cpu(),
            "scale_e_post": e_scale,
        }

    # Rotate W = T_D @ U_m -> (K, D, m)
    w_dev = torch.matmul(t_dct[None, :, :], u_dev)
    scales_16 = _peak_scales_fp16_batched(w_dev, bits)  # (K, m) fp16 on dev
    s_eff = scales_16.float().double()  # (K, m) f64

    h_entry = hess_cache.get(cache_key, covs_cpu)
    h_raw_dev = h_entry["h_raw_cpu"].to(device=dev)
    h_g_dev = h_entry["h_g_cpu"].to(device=dev)

    if solver == "rtn_peak":
        w_hat_dev, u_codes_dev = _quantize_step_tensor(w_dev, s_eff[:, None, :], bits)
    elif solver == "gptq":
        perms = h_entry["perms_cpu"].to(device=dev)       # (K, D)
        inv_perms = h_entry["inv_perms_cpu"].to(device=dev)
        r_up = h_entry["r_ups_cpu"].to(device=dev)        # (K, D, D)

        # Permute rows per cluster: W_work[c, i, :] = W[c, perms[c, i], :]
        p_idx = perms[:, :, None].expand(k, d, m)
        w_work = torch.gather(w_dev, dim=1, index=p_idx).clone()
        w_hat_p = torch.empty_like(w_work)
        u_codes_p = torch.empty((k, d, m), dtype=torch.uint8, device=dev)

        for i in range(d):
            w_i = w_work[:, i, :]
            w_q, u_c = _quantize_step_tensor(w_i, s_eff, bits)
            w_hat_p[:, i, :] = w_q
            u_codes_p[:, i, :] = u_c
            err = w_i - w_q
            if i + 1 < d:
                coeff = r_up[:, i, i + 1 :] / r_up[:, i, i : i + 1]  # (K, D-1-i)
                w_work[:, i + 1 :, :] -= coeff[:, :, None] * err[:, None, :]

        inv_idx = inv_perms[:, :, None].expand(k, d, m)
        w_hat_dev = torch.gather(w_hat_p, dim=1, index=inv_idx)
        u_codes_dev = torch.gather(u_codes_p, dim=1, index=inv_idx)
        del perms, inv_perms, r_up, w_work, w_hat_p, u_codes_p
    else:
        raise ValueError(f"Unsupported solver={solver!r}")

    encode_ms = (perf_counter() - t_enc0) * 1000.0

    # Exact bit-level pack & round-trip unpack verification
    u_np = u_codes_dev.cpu().numpy()
    sc_np = np.ascontiguousarray(scales_16.cpu().numpy(), dtype=np.float16)
    packed_codes = pack_unsigned_nbits(u_np, bits)
    packed_scales = sc_np.tobytes()
    packed_basis = packed_codes + packed_scales
    expected_b = k * m * bytes_per_col(d, bits)
    assert len(packed_basis) == expected_b, f"Basis bytes {len(packed_basis)} != {expected_b}"

    # Decode time: unpack -> dequantize -> inverse DCT -> reduced QR
    t_ld0 = perf_counter()
    unpacked_u = unpack_unsigned_nbits(packed_codes, k, d, m, bits)
    assert np.array_equal(unpacked_u, u_np), f"Round-trip {bits}-bit pack/unpack mismatch!"
    dec_sc = np.frombuffer(packed_scales, dtype=np.float16).reshape(k, m)
    w_dec_dev = _dequantize_codes_batched(unpacked_u, dec_sc, bits).to(device=dev)
    u_hat_dev = torch.matmul(t_dct.T[None, :, :], w_dec_dev)  # (K, D, m) f64
    q_f64, _ = torch.linalg.qr(u_hat_dev, mode="reduced")     # (K, D, m) f64
    q_dev = q_f64.float()
    load_ms = (perf_counter() - t_ld0) * 1000.0

    # Exact Proposition 1 telemetry per cluster
    delta = w_dec_dev - w_dev  # (K, D, m)
    obj_hg_vec = (delta * torch.matmul(h_g_dev, delta)).sum(dim=(1, 2))
    obj_hr_vec = (delta * torch.matmul(h_raw_dev, delta)).sum(dim=(1, 2))
    delta_norms = torch.linalg.matrix_norm(delta, ord=2)  # (K,)
    svals = torch.linalg.svdvals(u_hat_dev)               # (K, m)
    sigma_mins = svals[:, -1] if m > 0 else torch.ones((k,), dtype=torch.float64, device=dev)

    # Orthonormality error ||Q^T Q - I||_F
    eye_m = torch.eye(m, dtype=torch.float64, device=dev)[None, :, :]
    qtq = torch.matmul(q_f64.transpose(1, 2), q_f64)
    ortho_errs = torch.linalg.matrix_norm(qtq - eye_m, ord="fro")

    # Post-QR normal energy per cluster: tr(Q_c^T C_c^reg Q_c)
    cq_post = torch.matmul(c_dev, q_f64)
    post_e_vec = (q_f64 * cq_post).sum(dim=(1, 2))

    # Proposition 1 check: 0 <= post_e - exact_e <= obj_hr / sigma_min^2
    diff_e = post_e_vec - exact_e_vec
    rhs = obj_hr_vec / sigma_mins.square().clamp_min(1e-12)
    holds_vec = (diff_e >= -1e-5) & (diff_e <= rhs + 1e-5)

    n_w = counts_cpu.to(device=dev, dtype=torch.float64)
    w_sum = max(float(n_w.sum().item()), 1.0)
    w_exact = float((n_w * exact_e_vec).sum().item())
    w_post = float((n_w * post_e_vec).sum().item())
    weighted_ratio = w_post / max(w_exact, 1e-12)
    e_scale = w_post / w_sum

    del h_raw_dev, h_g_dev, w_dev, w_hat_dev, u_codes_dev, w_dec_dev, u_hat_dev, q_f64
    return q_dev, packed_basis, {
        "raw_basis_bytes": len(packed_basis),
        "obj_h_gamma": float((n_w * obj_hg_vec).sum().item() / w_sum),
        "obj_h_raw": float((n_w * obj_hr_vec).sum().item() / w_sum),
        "delta_spec_norm": float(delta_norms.max().item()),
        "min_sigma_min": float(sigma_mins.min().item()),
        "orthonorm_fro_err": float(ortho_errs.max().item()),
        "weighted_energy_ratio": weighted_ratio,
        "prop1_delta_lt_1_frac": float((delta_norms < 1.0).float().mean().item()),
        "prop1_bound_pass_frac": float(holds_vec.float().mean().item()),
        "prop1_bound_all_holds": int(bool(holds_vec.all().item())),
        "encode_ms": encode_ms,
        "load_ms": load_ms,
        "cluster_e_post": post_e_vec.float().cpu(),
        "scale_e_post": e_scale,
    }


# ==============================================================================
# Exact Budget Allocation & Bank Builder (1s / 2s_hyb / 2s_asym / 2s_sym)
# ==============================================================================
def allocate_local_columns(
    arm_cfg: dict[str, Any],
    scale_models: list[dict[str, Any]],
) -> tuple[list[int], int]:
    """Compute exact column counts [m_s0, m_s1, ...] within arm_cfg['budget_kib'] with spillover.

    Returns (m_per_scale, header_reserve_bytes).
    """
    solver = arm_cfg["solver"]
    scales: tuple[int, ...] = tuple(arm_cfg["scales"])
    n_s = len(scales)

    if solver == "uncomp_fp32":
        # Full complement D - k_top (mean across clusters or exact full complement per scale;
        # for uniform tensor shape [K, D, m], use max(D - k_top_c) capped at D - 1, or global D - k_top for K=1).
        ms = []
        for sm in scale_models:
            d = int(sm["D"])
            if sm["K"] == 1:
                ms.append(d - int(sm["k_tops"][0]))
            else:
                # Use median complement rank across clusters (matches LocalSubspaceAD expected codim)
                comp_ranks = [d - int(kt) for kt in sm["k_tops"]]
                ms.append(max(1, int(round(float(np.median(comp_ranks))))))
        return ms, 0

    budget_bytes = int(round(float(arm_cfg["budget_kib"]) * 1024.0))
    bits = int(arm_cfg["bits"])
    mean_mode = arm_cfg["mean_mode"]
    cal_mode = arm_cfg.get("cal_mode", "none")

    is_global_parity = (
        n_s == 2
        and all(sm["K"] == 1 for sm in scale_models)
        and mean_mode == "fp16"
        and arm_cfg.get("arch", "") == "glob_2s"
    )
    header_bytes = GLOBAL_SC3B_HEADER_BYTES if is_global_parity else LOCAL_HEADER_RESERVE_BYTES
    avail = budget_bytes - header_bytes

    b_col = bytes_per_col(int(scale_models[0]["D"]), bits)
    fixed = []
    caps = []
    ks = []
    for sm in scale_models:
        k_s = int(sm["K"])
        d_s = int(sm["D"])
        ks.append(k_s)
        f_s = mean_storage_bytes(k_s, d_s, mean_mode)
        if cal_mode == "cal_reg" and k_s > 1:
            f_s += 2 * k_s  # 2 B FP16 per cluster
        fixed.append(f_s)
        if k_s == 1:
            caps.append(max(1, d_s - int(sm["k_tops"][0])))
        else:
            caps.append(d_s - 1)

    if n_s == 1:
        rem = avail - fixed[0]
        m0 = min(caps[0], rem // (ks[0] * b_col))
        if m0 < 1:
            raise ValueError(
                f"Infeasible single-scale arm {arm_cfg['arm']}: budget={budget_bytes} B, "
                f"header+fixed={header_bytes + fixed[0]} B, K={ks[0]}, b_col={b_col}"
            )
        return [int(m0)], header_bytes

    if n_s == 2:
        # Exact parity path for Global K=1 equal-budget split (matches allocate_equal_budget_cols)
        if ks[0] == 1 and ks[1] == 1 and abs(float(arm_cfg.get("budget_split", (0.5, 0.5))[0]) - 0.5) < 1e-6:
            rem = avail - fixed[0] - fixed[1]
            tot_cols = rem // b_col
            c0 = min(caps[0], tot_cols // 2)
            c1 = min(caps[1], tot_cols - c0)
            left = tot_cols - c0 - c1
            if left > 0 and c0 < caps[0]:
                add = min(left, caps[0] - c0)
                c0 += add
                left -= add
            if left > 0 and c1 < caps[1]:
                add = min(left, caps[1] - c1)
                c1 += add
            if c0 < 1 or c1 < 1:
                raise ValueError(f"Infeasible 2-scale global arm {arm_cfg['arm']}")
            return [int(c0), int(c1)], header_bytes

        # General 2-scale split with automatic full-complement spillover (2s_hyb, 2s_asym, 2s_sym)
        frac0, frac1 = arm_cfg.get("budget_split", (0.30, 0.70))
        b0_target = int(round(avail * float(frac0)))
        rem0 = b0_target - fixed[0]
        m0 = min(caps[0], max(1, rem0 // (ks[0] * b_col)))
        used0 = fixed[0] + m0 * ks[0] * b_col

        rem1 = avail - used0 - fixed[1]
        m1 = min(caps[1], rem1 // (ks[1] * b_col))
        # If scale 1 still has leftover bytes after hitting cap, spill back into scale 0
        used1 = fixed[1] + max(m1, 0) * ks[1] * b_col
        rem_back = avail - used0 - used1
        if rem_back >= ks[0] * b_col and m0 < caps[0]:
            add0 = min(caps[0] - m0, rem_back // (ks[0] * b_col))
            m0 += add0

        if m0 < 1 or m1 < 1:
            raise ValueError(
                f"Infeasible 2-scale arm {arm_cfg['arm']}: budget={budget_bytes} B, "
                f"K={ks}, fixed={fixed}, m={[m0, m1]}"
            )
        return [int(m0), int(m1)], header_bytes

    raise ValueError(f"Unsupported n_scales={n_s}")


@torch.no_grad()
def build_local_bank(
    fit_bundle: dict[str, Any],
    arm_cfg: dict[str, Any],
    hess_cache: HessianCholeskyCache,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one ready-to-score multi-scale local/global bank + exact serialized byte accounting."""
    scales: tuple[int, ...] = tuple(arm_cfg["scales"])
    ks_req: tuple[int, ...] = tuple(arm_cfg["ks"])
    shrunk = bool(arm_cfg.get("shrink", True))
    mean_mode = arm_cfg["mean_mode"]
    cal_mode = arm_cfg.get("cal_mode", "none")
    solver = arm_cfg["solver"]
    bits = int(arm_cfg["bits"])

    scale_models = []
    cache_keys = []
    for s_idx, k_req in zip(scales, ks_req):
        key = (int(s_idx), int(k_req), True if k_req == 1 else shrunk)
        if key not in fit_bundle["local"]:
            raise KeyError(f"Missing fitted local model for key={key} in arm {arm_cfg['arm']}")
        scale_models.append(fit_bundle["local"][key])
        cache_keys.append(key)

    m_per_scale, header_reserve = allocate_local_columns(arm_cfg, scale_models)

    # Exact flat binary container packing verification
    actual_header = struct.pack(
        "<4sBBBBf",
        b"LSQ2",
        len(scales),
        bits,
        1 if mean_mode == "fp16" else (2 if mean_mode == "int8_res" else 3),
        1 if cal_mode == "cal_reg" else 0,
        float(arm_cfg.get("budget_kib", 0.0)),
    )
    payload_bytes = bytearray()
    heads: list[dict[str, Any]] = []

    tot_encode_ms = 0.0
    tot_load_ms = 0.0
    tot_obj_hg = 0.0
    tot_obj_hr = 0.0
    max_delta = 0.0
    min_sigma = 1.0
    max_ortho = 0.0
    ratios = []
    pass_fracs = []
    delta_lt1_fracs = []
    all_holds = 1
    k_effs = []
    k_tops_mean = []
    raw_uncomp_bytes = 0

    for s_idx, sm, c_key, m_s in zip(scales, scale_models, cache_keys, m_per_scale):
        k_eff = int(sm["K"])
        d = int(sm["D"])
        k_effs.append(k_eff)
        k_tops_mean.append(round(float(np.mean(sm["k_tops"])), 1))

        # Select m_s lowest-variance eigenvectors (complement / minor side forced!)
        u_true = sm["eigvecs"][:, :, d - m_s : d].contiguous()  # (K, D, m_s) f64 CPU

        # Encode/decode means (FP16 / INT8 residual / LDCT-INT8 residual)
        if solver in ("fp32_oracle", "uncomp_fp32"):
            mu_dec = sm["mu"].float().to(device)
            mean_bytes = b""
            raw_uncomp_bytes += k_eff * d * 4
        else:
            mu_dec_cpu, mean_bytes = encode_decode_means(
                sm["mu"], sm["mu_global"], mean_mode, hess_cache.dct_cpu
            )
            mu_dec = mu_dec_cpu.to(device)
            payload_bytes.extend(mean_bytes)

        # Quantize & QR-orthonormalize bases
        q_dev, basis_bytes, q_meta = quantize_local_bases(
            u_true,
            sm["covs"],
            sm["counts"],
            hess_cache,
            c_key,
            bits=bits,
            solver=solver,
        )
        if solver in ("fp32_oracle", "uncomp_fp32"):
            raw_uncomp_bytes += q_meta["raw_basis_bytes"]
        else:
            payload_bytes.extend(basis_bytes)

        # Optional per-cluster floor-regularized calibration (stored as FP16 -> +2*K B)
        cal_denom = None
        if cal_mode == "cal_reg" and k_eff > 1:
            e_vec = q_meta["cluster_e_post"].clamp_min(1e-8)
            med = float(torch.median(e_vec).item())
            denom_16 = (e_vec + 0.5 * max(med, 1e-8)).to(torch.float16)
            if solver not in ("fp32_oracle", "uncomp_fp32"):
                payload_bytes.extend(np.ascontiguousarray(denom_16.numpy()).tobytes())
            cal_denom = denom_16.float().to(device)

        # Scale-level normal energy scalar (2 B FP16 inside header for fuse_eq; floor 1e-3 prevents 1/0 blowup)
        e_scale_16 = np.float16(max(q_meta["scale_e_post"], 1e-3))
        actual_header += struct.pack("<HHHH", int(s_idx), k_eff, m_s, int(e_scale_16.view(np.uint16)))
        e_scale_val = float(e_scale_16.astype(np.float32))

        heads.append({
            "scale_idx": int(s_idx),
            "K": k_eff,
            "K_requested": int(sm.get("K_requested", k_eff)),
            "m": int(m_s),
            "D": d,
            "mu": mu_dec,            # (K, D) fp32 on device
            "Q": q_dev,              # (K, D, m) fp32 on device
            "cal_denom": cal_denom,  # (K,) fp32 on device or None
            "e_scale": max(e_scale_val, 1e-3),
            "mean_cache_key": (int(s_idx), int(sm.get("K_requested", k_eff)), "fp32" if solver in ("fp32_oracle", "uncomp_fp32") else mean_mode),
        })

        tot_encode_ms += q_meta["encode_ms"]
        tot_load_ms += q_meta["load_ms"]
        tot_obj_hg += q_meta["obj_h_gamma"]
        tot_obj_hr += q_meta["obj_h_raw"]
        max_delta = max(max_delta, q_meta["delta_spec_norm"])
        min_sigma = min(min_sigma, q_meta["min_sigma_min"])
        max_ortho = max(max_ortho, q_meta["orthonorm_fro_err"])
        ratios.append(q_meta["weighted_energy_ratio"])
        pass_fracs.append(q_meta["prop1_bound_pass_frac"])
        delta_lt1_fracs.append(q_meta["prop1_delta_lt_1_frac"])
        all_holds = min(all_holds, q_meta["prop1_bound_all_holds"])

    if solver in ("fp32_oracle", "uncomp_fp32"):
        raw_bytes = raw_uncomp_bytes
    else:
        assert len(actual_header) <= header_reserve, f"Header {len(actual_header)} > reserve {header_reserve}"
        # Count reserved header so reported bytes conservatively match budget accounting (and parity anchors)
        raw_bytes = header_reserve + len(payload_bytes)
        budget_bytes = int(round(float(arm_cfg["budget_kib"]) * 1024.0))
        assert raw_bytes <= budget_bytes, (
            f"Budget overflow for {arm_cfg['arm']}: raw_bytes={raw_bytes} > budget={budget_bytes}"
        )

    bank = {
        "arm": arm_cfg["arm"],
        "heads": heads,
        "routing": arm_cfg["routing"],
        "fusion_mode": arm_cfg.get("fusion_mode", "fuse_eq"),
        "scale_weights": tuple(arm_cfg.get("scale_weights", (0.4, 0.6) if len(scales) == 2 else (1.0,))),
    }
    meta = {
        "raw_bytes": int(raw_bytes),
        "kib": round(raw_bytes / 1024.0, 2),
        "actual_header_bytes": len(actual_header),
        "cols_scale0": int(m_per_scale[0]) if 0 in scales else 0,
        "cols_scale1": int(m_per_scale[scales.index(1)]) if 1 in scales else 0,
        "k_eff_scale0": int(k_effs[0]) if 0 in scales else 0,
        "k_eff_scale1": int(k_effs[scales.index(1)]) if 1 in scales else 0,
        "k_top_mean_s0": float(k_tops_mean[0]) if 0 in scales else 0.0,
        "k_top_mean_s1": float(k_tops_mean[scales.index(1)]) if 1 in scales else 0.0,
        "obj_h_gamma": round(tot_obj_hg, 6),
        "obj_h_raw": round(tot_obj_hr, 6),
        "delta_spec_norm": round(max_delta, 5),
        "sigma_min_uhat": round(min_sigma, 5),
        "orthonorm_fro_err": round(max_ortho, 6),
        "build_energy_ratio": round(float(np.mean(ratios)), 4),
        "prop1_delta_lt_1_frac": round(float(np.mean(delta_lt1_fracs)), 4),
        "prop1_bound_pass_frac": round(float(np.mean(pass_fracs)), 4),
        "prop1_bound_holds": int(all_holds),
        "encode_ms": round(tot_encode_ms, 3),
        "load_ms": round(tot_load_ms, 3),
    }
    return bank, meta


# ==============================================================================
# Fast Vectorized Scoring (argsort nearest / top2 + min_all) & Multi-Scale Fusion
# ==============================================================================
@torch.no_grad()
def _score_routed_indices(
    x: torch.Tensor,
    mu: torch.Tensor,
    q_mat: torch.Tensor,
    cids: torch.Tensor,
    cal_denom: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ||Q_{cid}^T (x - mu_{cid})||^2 for all tokens via argsort contiguous slice GEMMs."""
    k = int(mu.shape[0])
    order = torch.argsort(cids)
    x_ord = x[order]
    counts = torch.bincount(cids, minlength=k).tolist()
    err_ord = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    off = 0
    for c in range(k):
        cnt = int(counts[c])
        if cnt == 0:
            continue
        z = x_ord[off : off + cnt] - mu[c]
        r = (z @ q_mat[c]).square().sum(dim=-1)
        if cal_denom is not None:
            r = r / cal_denom[c]
        err_ord[off : off + cnt] = r
        off += cnt
    err = torch.empty_like(err_ord)
    err[order] = err_ord
    return err


@torch.no_grad()
def score_local_head(
    tokens: torch.Tensor,
    head: dict[str, Any],
    routing: str,
    device: torch.device,
    *,
    batch_size: int = 16,
    routing_cache: dict[tuple[Any, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Score one scale's tokens (N, P, D) -> raw residual map (N, side_p, side_p) on device."""
    n_imgs, n_patches, dim = int(tokens.shape[0]), int(tokens.shape[1]), int(tokens.shape[2])
    side_p = int(round(math.sqrt(n_patches)))
    if side_p * side_p != n_patches:
        raise ValueError(f"Non-square patch grid: {n_patches}")

    k = int(head["K"])
    mu = head["mu"]
    q_mat = head["Q"]
    cal_denom = head["cal_denom"]
    m_key = head["mean_cache_key"]

    out_chunks = []
    for start in range(0, n_imgs, batch_size):
        x = tokens[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
        if k == 1:
            z = x - mu[0]
            err = (z @ q_mat[0]).square().sum(dim=-1)
        elif routing in ("nearest", "top2"):
            ck = (m_key, start)
            if routing_cache is not None and ck in routing_cache:
                top2_ids = routing_cache[ck]
            else:
                d2 = torch.cdist(x, mu)  # (N_tok, K)
                q_need = min(2, k)
                top2_ids = d2.topk(q_need, dim=1, largest=False).indices
                if routing_cache is not None:
                    routing_cache[ck] = top2_ids
            err = _score_routed_indices(x, mu, q_mat, top2_ids[:, 0], cal_denom)
            if routing == "top2" and k >= 2:
                err2 = _score_routed_indices(x, mu, q_mat, top2_ids[:, 1], cal_denom)
                err = torch.minimum(err, err2)
        elif routing == "min_all":
            best = None
            for c in range(k):
                z = x - mu[c]
                r = (z @ q_mat[c]).square().sum(dim=-1)
                if cal_denom is not None:
                    r = r / cal_denom[c]
                best = r if best is None else torch.minimum(best, r)
            assert best is not None
            err = best
        else:
            raise ValueError(f"Unsupported routing={routing!r}")
        out_chunks.append(err.reshape(-1, side_p, side_p))
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def score_local_bank(
    tokens_per_scale: list[torch.Tensor],
    bank: dict[str, Any],
    device: torch.device,
    *,
    out_size: tuple[int, int],
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    mtop_frac: float = 0.01,
    batch_size: int = 16,
    routing_cache: dict[tuple[Any, int], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a multi-scale or single-scale local/global bank -> (image_scores (N,), maps (N, H, W))."""
    from lasq_ad.scoring import gaussian_blur_separable, mtop1p_score

    heads = bank["heads"]
    routing = bank["routing"]
    fusion_mode = bank["fusion_mode"]
    weights = bank["scale_weights"]

    maps_up: list[torch.Tensor] = []
    for head in heads:
        s_idx = int(head["scale_idx"])
        raw_map = score_local_head(
            tokens_per_scale[s_idx], head, routing, device,
            batch_size=batch_size, routing_cache=routing_cache,
        )
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)

        if len(heads) > 1:
            if fusion_mode in ("fuse_eq", "fuse_max", "fuse_geom"):
                up = up / float(head["e_scale"])
            elif fusion_mode == "fuse_divm":
                up = up / float(max(int(head["m"]), 1))
            elif fusion_mode == "fuse_raw":
                pass
            else:
                raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}")
        maps_up.append(up)

    if len(maps_up) == 1:
        fused = maps_up[0]
    elif fusion_mode == "fuse_max":
        fused = torch.maximum(maps_up[0], maps_up[1])
    elif fusion_mode == "fuse_geom":
        w0, w1 = float(weights[0]), float(weights[1])
        fused = maps_up[0].clamp_min(1e-8).pow(w0) * maps_up[1].clamp_min(1e-8).pow(w1)
    elif fusion_mode == "fuse_eq":
        # Preserve natural dynamic range by rescaling only by relative ratio (mathematically identical to w0*M0/e0 + w1*M1/e1)
        e0 = float(heads[0]["e_scale"])
        fused = e0 * (float(weights[0]) * maps_up[0] + float(weights[1]) * maps_up[1])
    else:
        fused = float(weights[0]) * maps_up[0] + float(weights[1]) * maps_up[1]

    scores = mtop1p_score(fused, frac=mtop_frac)
    return scores, fused


# ==============================================================================
# Ultra-Low-RAM Streaming 65,536-Bin FP16 Histogram Evaluator (~2 MiB RAM/arm)
# ==============================================================================
def _float16_to_ordered_u16(arr_f16: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr_f16, dtype=np.float16).view(np.uint16).ravel()
    neg_mask = (u & np.uint16(0x8000)) != 0
    is_neg_zero = u == np.uint16(0x8000)
    out = np.where(neg_mask & (~is_neg_zero), (~u) & np.uint16(0xFFFF), u ^ np.uint16(0x8000))
    return np.where(is_neg_zero, np.uint16(0x8000), out)


def _float16_to_ordered_u16_torch(arr_f16: torch.Tensor) -> torch.Tensor:
    """Exact bit-identical GPU/CPU torch equivalent of _float16_to_ordered_u16 -> int32 in [0, 65535]."""
    u = arr_f16.contiguous().view(torch.int16).reshape(-1).to(torch.int32) & 0xFFFF
    neg_mask = (u & 0x8000) != 0
    is_neg_zero = u == 0x8000
    out = torch.where(neg_mask & (~is_neg_zero), (~u) & 0xFFFF, u ^ 0x8000)
    return torch.where(is_neg_zero, torch.full_like(out, 0x8000), out)


class StreamingFP16HistEvaluator:
    """Streaming exact 65,536-bin float16 histogram evaluator across multiple arms simultaneously.
    Supports bit-identical GPU bincount acceleration via `update_chunk_tensors` (~300x faster on Colab!)."""

    def __init__(self, labels: np.ndarray, masks: np.ndarray, arm_names: list[str], device: torch.device | None = None) -> None:
        from lasq_ad.metrics import ExtendedLocalization

        self.labels = np.asarray(labels, dtype=np.int64).ravel()
        self.n_test = int(len(self.labels))
        has_mask = masks.reshape(self.n_test, -1).any(axis=1)
        self.valid_loc = ~((self.labels == 1) & (~has_mask))
        self.n_anom_without_mask = int((~self.valid_loc).sum())
        valid_masks = masks if bool(self.valid_loc.all()) else masks[self.valid_loc]
        self.ev = ExtendedLocalization(valid_masks)
        self.region_ids_3d = self.ev.region_ids_3d
        self.eval_size = (int(masks.shape[1]), int(masks.shape[2]))
        self.device = device if (device is not None and device.type == "cuda") else None

        self.scores: dict[str, np.ndarray] = {k: np.empty(self.n_test, dtype=np.float32) for k in arm_names}
        self.bg_hist: dict[str, np.ndarray] = {k: np.zeros(65536, dtype=np.int64) for k in arm_names}
        self.fg_count: dict[str, np.ndarray] = {k: np.zeros(65536, dtype=np.int64) for k in arm_names}
        self.fg_w0: dict[str, np.ndarray] = {k: np.zeros(65536, dtype=np.float64) for k in arm_names}
        self.fg_w1: dict[str, np.ndarray] = {k: np.zeros(65536, dtype=np.float64) for k in arm_names}
        self.max_map_val: dict[str, float] = {k: 0.0 for k in arm_names}
        self.valid_cursor = 0

        if self.device is not None:
            self._w0_dev = torch.from_numpy(np.ascontiguousarray(self.ev.weights[0], dtype=np.float64)).to(self.device)
            self._w1_dev = (
                torch.from_numpy(np.ascontiguousarray(self.ev.weights[1], dtype=np.float64)).to(self.device)
                if self.ev.small_count > 0 else None
            )
            self._bg_dev = {k: torch.zeros(65536, dtype=torch.int64, device=self.device) for k in arm_names}
            self._fgc_dev = {k: torch.zeros(65536, dtype=torch.int64, device=self.device) for k in arm_names}
            self._fgw0_dev = {k: torch.zeros(65536, dtype=torch.float64, device=self.device) for k in arm_names}
            self._fgw1_dev = {k: torch.zeros(65536, dtype=torch.float64, device=self.device) for k in arm_names}
        else:
            self._w0_dev = self._w1_dev = None
            self._bg_dev = self._fgc_dev = self._fgw0_dev = self._fgw1_dev = None

    @torch.no_grad()
    def update_chunk_tensors(
        self,
        start: int,
        end: int,
        chunk_scores: dict[str, np.ndarray],
        chunk_maps_f16_dev: dict[str, torch.Tensor],
        chunk_maxes: dict[str, float] | None = None,
    ) -> None:
        """GPU-accelerated exact 65,536-bin FP16 histogram update (zero large GPU->CPU map copies)."""
        if self.device is None:
            chunk_np = {k: v.cpu().numpy() for k, v in chunk_maps_f16_dev.items()}
            self.update_chunk(start, end, chunk_scores, chunk_np, chunk_maxes)
            return

        assert self._bg_dev is not None and self._fgc_dev is not None
        assert self._fgw0_dev is not None and self._fgw1_dev is not None and self._w0_dev is not None

        sub_ok = self.valid_loc[start:end]
        n_ok = int(sub_ok.sum())
        all_ok = bool(sub_ok.all())
        if n_ok > 0:
            r_dev = torch.from_numpy(
                np.ascontiguousarray(self.region_ids_3d[self.valid_cursor : self.valid_cursor + n_ok])
            ).to(device=self.device, dtype=torch.long).reshape(-1)
            is_bg = r_dev == 0
            fg_mask = ~is_bg
            has_fg = bool(fg_mask.any().item())
            if has_fg:
                fr = r_dev[fg_mask]
                w0_fg = self._w0_dev[fr]
                w1_fg = self._w1_dev[fr] if self._w1_dev is not None else None
            else:
                w0_fg = w1_fg = None
            sub_ok_dev = None if all_ok else torch.from_numpy(sub_ok).to(device=self.device)
        else:
            is_bg = fg_mask = w0_fg = w1_fg = sub_ok_dev = None
            has_fg = False

        for arm, sc in chunk_scores.items():
            self.scores[arm][start:end] = sc
            if chunk_maxes is not None and arm in chunk_maxes:
                self.max_map_val[arm] = max(self.max_map_val[arm], float(chunk_maxes[arm]))
            if n_ok == 0 or is_bg is None or fg_mask is None:
                continue
            mp = chunk_maps_f16_dev[arm]
            if sub_ok_dev is not None:
                mp = mp[sub_ok_dev]
            keys = _float16_to_ordered_u16_torch(mp)
            self._bg_dev[arm] += torch.bincount(keys[is_bg], minlength=65536)
            if has_fg and w0_fg is not None:
                fk = keys[fg_mask]
                self._fgc_dev[arm] += torch.bincount(fk, minlength=65536)
                self._fgw0_dev[arm] += torch.bincount(fk, weights=w0_fg, minlength=65536)
                if w1_fg is not None:
                    self._fgw1_dev[arm] += torch.bincount(fk, weights=w1_fg, minlength=65536)

        self.valid_cursor += n_ok

    def _sync_device_hists(self, arm: str) -> None:
        if self.device is not None and self._bg_dev is not None:
            self.bg_hist[arm] = self._bg_dev[arm].cpu().numpy()
            self.fg_count[arm] = self._fgc_dev[arm].cpu().numpy()
            self.fg_w0[arm] = self._fgw0_dev[arm].cpu().numpy()
            self.fg_w1[arm] = self._fgw1_dev[arm].cpu().numpy()

    def update_chunk(
        self,
        start: int,
        end: int,
        chunk_scores: dict[str, np.ndarray],
        chunk_maps_fp16: dict[str, np.ndarray],
        chunk_maxes: dict[str, float] | None = None,
    ) -> None:
        sub_ok = self.valid_loc[start:end]
        n_ok = int(sub_ok.sum())
        r_slice = self.region_ids_3d[self.valid_cursor : self.valid_cursor + n_ok].ravel() if n_ok > 0 else None
        is_bg = (r_slice == 0) if r_slice is not None else None
        has_fg = (not bool(is_bg.all())) if is_bg is not None else False
        if has_fg and r_slice is not None and is_bg is not None:
            fr = r_slice[~is_bg]
            w0_fg = self.ev.weights[0, fr]
            w1_fg = self.ev.weights[1, fr] if self.ev.small_count > 0 else None
        else:
            fr = w0_fg = w1_fg = None

        for arm, sc in chunk_scores.items():
            self.scores[arm][start:end] = sc
            if chunk_maxes is not None and arm in chunk_maxes:
                self.max_map_val[arm] = max(self.max_map_val[arm], float(chunk_maxes[arm]))
            if n_ok == 0 or r_slice is None or is_bg is None:
                continue
            mp = chunk_maps_fp16[arm]
            if not bool(sub_ok.all()):
                mp = mp[sub_ok]
            keys = _float16_to_ordered_u16(mp)
            self.bg_hist[arm] += np.bincount(keys[is_bg], minlength=65536)
            if has_fg and w0_fg is not None:
                fk = keys[~is_bg]
                self.fg_count[arm] += np.bincount(fk, minlength=65536)
                self.fg_w0[arm] += np.bincount(fk, weights=w0_fg, minlength=65536)
                if w1_fg is not None:
                    self.fg_w1[arm] += np.bincount(fk, weights=w1_fg, minlength=65536)

        self.valid_cursor += n_ok

    def finalize_arm(self, arm: str) -> dict[str, Any]:
        from lasq_ad.metrics import binary_auroc_and_ap

        self._sync_device_hists(arm)
        img_auroc, _ = binary_auroc_and_ap(self.labels, self.scores[arm].astype(np.float64))
        bg_h = self.bg_hist[arm]
        fg_c_h = self.fg_count[arm]
        nz = np.flatnonzero((bg_h + fg_c_h) > 0)[::-1]
        bg_c = bg_h[nz].astype(np.float64)
        fg_c = fg_c_h[nz].astype(np.float64)
        tot_neg = float(self.ev.background_count)
        tot_pos = float(fg_c.sum())

        fp = np.cumsum(bg_c)
        tp = np.cumsum(fg_c)
        fpr = np.concatenate([[0.0], fp / max(tot_neg, 1.0)])
        tpr = np.concatenate([[0.0], tp / max(tot_pos, 1.0)])
        pixel_auroc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5))
        recall = tp / max(tot_pos, 1.0)
        precision = tp / np.maximum(tp + fp, 1.0)
        recall_prev = np.concatenate([[0.0], recall[:-1]])
        pixel_ap = float(np.sum((recall - recall_prev) * precision))

        def _integrate(w_hist: np.ndarray, cap: float) -> float:
            ov = np.concatenate([[0.0], np.cumsum(w_hist[nz])])
            idx = int(np.searchsorted(fpr, cap, side="right")) - 1
            idx = max(0, min(idx, len(fpr) - 1))
            area = float(np.sum((fpr[1 : idx + 1] - fpr[:idx]) * (ov[1 : idx + 1] + ov[:idx]) * 0.5))
            width = cap - fpr[idx]
            if width > 0.0 and idx + 1 < len(fpr):
                denom = max(fpr[idx + 1] - fpr[idx], 1e-12)
                end_y = ov[idx] + (ov[idx + 1] - ov[idx]) * width / denom
                area += float(width * (ov[idx] + end_y) * 0.5)
            return area / cap

        return {
            "image_auroc": float(img_auroc) if img_auroc is not None else 0.0,
            "pixel_auroc": pixel_auroc,
            "pixel_ap": pixel_ap,
            "aupro_05": _integrate(self.fg_w0[arm], 0.05),
            "aupro_30": _integrate(self.fg_w0[arm], 0.30),
            "small_aupro_05": _integrate(self.fg_w1[arm], 0.05) if self.ev.small_count > 0 else None,
            "n_anom_without_mask": self.n_anom_without_mask,
            "max_map_val": round(float(self.max_map_val[arm]), 2),
        }


# ==============================================================================
# Paired Class-Level Statistics (Bootstrap 95% CI + Wilcoxon + Holm, +/- 0.5 pp)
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
# Core Unit Self-Tests (Math Parity, Byte Limits, Prop 1, Vectorized Routing)
# ==============================================================================
def run_core_unit_tests(device: torch.device | None = None) -> dict[str, Any]:
    """Fast deterministic unit tests verifying math parity, bit packing, Prop 1, & routing."""
    dev = device if device is not None else torch.device("cpu")
    rng = np.random.default_rng(1234)
    torch.manual_seed(1234)

    # 1) Exact 4-bit / 3-bit / 2-bit pack/unpack round-trip across odd & even dims
    for bits in (4, 3, 2):
        max_u = (1 << bits) - 1
        for d in (64, 767, 768):
            u = rng.integers(0, max_u + 1, size=(5, d, 13), dtype=np.uint8)
            buf = pack_unsigned_nbits(u, bits)
            assert len(buf) == 5 * 13 * ((d * bits + 7) // 8)
            rec = unpack_unsigned_nbits(buf, 5, d, 13, bits)
            assert np.array_equal(u, rec), f"Pack/unpack failed for bits={bits}, d={d}"

    # 2) Batched GPTQ exact numerical parity vs sequential single-cluster reference
    d_small = 64
    k_test = 4
    m_test = 6
    dct_s = dct2_matrix_f64(d_small, device=dev)
    a_mat = torch.randn((k_test, 200, d_small), dtype=torch.float64, device=dev)
    covs_s = torch.matmul(a_mat.transpose(1, 2), a_mat) / 199.0
    ev_list, u_list = [], []
    for c in range(k_test):
        ev_c, evec_c, _ = _eigendecomp_cov_f64(covs_s[c])
        ev_list.append(ev_c)
        u_list.append(evec_c[:, d_small - m_test : d_small])
    u_batch = torch.stack(u_list, dim=0).cpu()
    covs_cpu = covs_s.cpu()
    counts_cpu = torch.full((k_test,), 200.0, dtype=torch.float64)

    hc = HessianCholeskyCache(d_small, dev, gamma=S2_GAMMA)
    for bits in (4, 3, 2):
        q_b, _, meta_b = quantize_local_bases(
            u_batch, covs_cpu, counts_cpu, hc, (0, k_test, True), bits=bits, solver="gptq"
        )
        assert meta_b["prop1_bound_all_holds"] == 1, f"Prop 1 failed at bits={bits}"
        assert meta_b["orthonorm_fro_err"] < 1e-5

        # Compare cluster 0 against independent sequential 1-cluster run
        hc_single = HessianCholeskyCache(d_small, dev, gamma=S2_GAMMA)
        q_0, _, meta_0 = quantize_local_bases(
            u_batch[0:1], covs_cpu[0:1], counts_cpu[0:1], hc_single, (0, 1, True), bits=bits, solver="gptq"
        )
        max_diff = float((q_b[0] - q_0[0]).abs().max().item())
        assert max_diff < 1e-5, f"Batched vs single GPTQ drift {max_diff} at bits={bits}"

    # 3) Vectorized argsort `nearest` & `top2` vs brute-force reference
    n_tok = 500
    x_t = torch.randn((n_tok, d_small), dtype=torch.float32, device=dev)
    mu_t = torch.randn((k_test, d_small), dtype=torch.float32, device=dev)
    q_t = torch.linalg.qr(torch.randn((k_test, d_small, m_test), device=dev), mode="reduced")[0]
    d2 = torch.cdist(x_t, mu_t)
    top2 = d2.topk(2, dim=1, largest=False).indices
    fast_near = _score_routed_indices(x_t, mu_t, q_t, top2[:, 0], None)
    fast_top2 = torch.minimum(fast_near, _score_routed_indices(x_t, mu_t, q_t, top2[:, 1], None))

    # Brute force all clusters
    all_r = torch.stack([((x_t - mu_t[c]) @ q_t[c]).square().sum(dim=-1) for c in range(k_test)], dim=1)
    bf_near = all_r[torch.arange(n_tok, device=dev), top2[:, 0]]
    bf_top2 = torch.minimum(bf_near, all_r[torch.arange(n_tok, device=dev), top2[:, 1]])
    assert float((fast_near - bf_near).abs().max().item()) < 1e-4
    assert float((fast_top2 - bf_top2).abs().max().item()) < 1e-4

    # 4) Mean compression round-trip accuracy (FP16, INT8 res, LDCT-INT8 res)
    mus_768 = torch.randn((16, 768), dtype=torch.float64) * 2.0
    mu_bar_768 = mus_768.mean(dim=0)
    dct_768 = dct2_matrix_f64(768)
    for mm in ("fp16", "int8_res", "int8_ldct"):
        dec, raw = encode_decode_means(mus_768, mu_bar_768, mm, dct_768)
        assert len(raw) == mean_storage_bytes(16, 768, mm)
        rel_err = float((dec.double() - mus_768).norm().item() / mus_768.norm().item())
        assert rel_err < 0.02, f"Mean error too large for {mm}: {rel_err}"

    return {"status": "PASS", "device": str(dev)}


# ==============================================================================
# PART 2: Stage 1 — Dev-27 Full Sweep (87 Arms, MVTec AD 15 + VisA 12)
# ==============================================================================
# Exact Dev-27 parity anchors (locked 100%-train 256x256 protocol)
EXPECTED_DEV27_PARITY = {
    "glob_2s_gptq4_64k": 84.39,
    "glob_2s_gptq4_16k": 78.28,
}

# Approximate total images (train + test) for balanced T4 x2 GPU sharding
DEV27_IMG_COUNTS: dict[tuple[str, str], int] = {
    ("mvtec_ad", "bottle"): 292, ("mvtec_ad", "cable"): 374, ("mvtec_ad", "capsule"): 351,
    ("mvtec_ad", "carpet"): 397, ("mvtec_ad", "grid"): 342, ("mvtec_ad", "hazelnut"): 501,
    ("mvtec_ad", "leather"): 369, ("mvtec_ad", "metal_nut"): 335, ("mvtec_ad", "pill"): 434,
    ("mvtec_ad", "screw"): 480, ("mvtec_ad", "tile"): 347, ("mvtec_ad", "toothbrush"): 102,
    ("mvtec_ad", "transistor"): 313, ("mvtec_ad", "wood"): 326, ("mvtec_ad", "zipper"): 391,
    ("visa", "candle"): 1100, ("visa", "capsules"): 702, ("visa", "cashew"): 600,
    ("visa", "chewinggum"): 603, ("visa", "fryum"): 600, ("visa", "macaroni1"): 1100,
    ("visa", "macaroni2"): 1100, ("visa", "pcb1"): 1104, ("visa", "pcb2"): 1101,
    ("visa", "pcb3"): 1106, ("visa", "pcb4"): 1105, ("visa", "pipe_fryum"): 600,
}

DEV27_CSV_COLS = [
    "dataset", "cls", "arm", "group", "arch", "scales", "ks",
    "bits", "solver", "budget_kib", "routing", "fusion_mode", "scale_weights",
    "mean_mode", "shrink", "cal_mode",
    "raw_bytes", "kib", "cols_scale0", "cols_scale1", "k_eff_scale0", "k_eff_scale1",
    "aupro_05_pct", "aupro_30_pct", "small_aupro_05_pct",
    "pixel_ap_pct", "pixel_auroc_pct", "image_auroc_pct", "pixel_snr",
    "obj_h_gamma", "obj_h_raw", "build_energy_ratio",
    "delta_spec_norm", "sigma_min_uhat", "orthonorm_fro_err",
    "prop1_delta_lt_1_frac", "prop1_bound_pass_frac", "prop1_bound_holds",
    "encode_ms", "load_ms", "score_ms", "n_train", "n_test",
]


# ==============================================================================
# Stage 1 Dev-27 Complete Arm Matrix (~87 arms in 1 backbone forward pass)
# ==============================================================================
def make_dev27_arms() -> list[dict[str, Any]]:
    def _a(
        arm: str,
        group: str,
        arch: str,
        scales: tuple[int, ...],
        ks: tuple[int, ...],
        bits: int,
        solver: str,
        budget_kib: float,
        *,
        routing: str = "top2",
        fusion_mode: str = "fuse_eq",
        scale_weights: tuple[float, ...] | None = None,
        budget_split: tuple[float, float] = (0.30, 0.70),
        mean_mode: str = "int8_res",
        shrink: bool = True,
        cal_mode: str = "none",
    ) -> dict[str, Any]:
        if scale_weights is None:
            scale_weights = (0.4, 0.6) if len(scales) == 2 else (1.0,)
        return {
            "arm": arm,
            "group": group,
            "arch": arch,
            "scales": scales,
            "ks": ks,
            "bits": bits,
            "solver": solver,
            "budget_kib": float(budget_kib),
            "routing": routing,
            "fusion_mode": fusion_mode,
            "scale_weights": scale_weights,
            "budget_split": budget_split,
            "mean_mode": mean_mode,
            "shrink": shrink,
            "cal_mode": cal_mode,
        }

    arms: list[dict[str, Any]] = [
        # --- Group 0: Global K=1 Parity & Single-Scale Baselines (7 arms) ---
        _a("glob_2s_gptq4_16k",   "g0_global", "glob_2s", (0, 1), (1, 1), 4, "gptq", 16.0,
           routing="nearest", fusion_mode="fuse_raw", budget_split=(0.5, 0.5), mean_mode="fp16"),
        _a("glob_2s_gptq4_32k",   "g0_global", "glob_2s", (0, 1), (1, 1), 4, "gptq", 32.0,
           routing="nearest", fusion_mode="fuse_raw", budget_split=(0.5, 0.5), mean_mode="fp16"),
        _a("glob_2s_gptq4_64k",   "g0_global", "glob_2s", (0, 1), (1, 1), 4, "gptq", 64.0,
           routing="nearest", fusion_mode="fuse_raw", budget_split=(0.5, 0.5), mean_mode="fp16"),
        _a("glob_2s_gptq4_128k",  "g0_global", "glob_2s", (0, 1), (1, 1), 4, "gptq", 128.0,
           routing="nearest", fusion_mode="fuse_raw", budget_split=(0.5, 0.5), mean_mode="fp16"),
        _a("glob_2s_gptq4_256k",  "g0_global", "glob_2s", (0, 1), (1, 1), 4, "gptq", 256.0,
           routing="nearest", fusion_mode="fuse_raw", budget_split=(0.5, 0.5), mean_mode="fp16"),
        _a("glob_1s784_gptq4_64k", "g0_global", "1s_784", (1,),   (1,),   4, "gptq", 64.0,
           routing="nearest", fusion_mode="fuse_raw", mean_mode="fp16"),
        _a("glob_1s392_gptq4_64k", "g0_global", "1s_392", (0,),   (1,),   4, "gptq", 64.0,
           routing="nearest", fusion_mode="fuse_raw", mean_mode="fp16"),

        # --- Group 1: Uncompressed FP32 Local Ceilings (6 arms) ---
        _a("uncomp_1s784_k4",     "g1_ceiling", "1s_784", (1,),   (4,),   32, "uncomp_fp32", 0.0),
        _a("uncomp_1s784_k8",     "g1_ceiling", "1s_784", (1,),   (8,),   32, "uncomp_fp32", 0.0),
        _a("uncomp_1s784_k16",    "g1_ceiling", "1s_784", (1,),   (16,),  32, "uncomp_fp32", 0.0),
        _a("uncomp_1s784_k32",    "g1_ceiling", "1s_784", (1,),   (32,),  32, "uncomp_fp32", 0.0),
        _a("uncomp_1s784_k64",    "g1_ceiling", "1s_784", (1,),   (64,),  32, "uncomp_fp32", 0.0),
        _a("uncomp_2s_hyb_k16",   "g1_ceiling", "2s_hyb", (0, 1), (1, 16), 32, "uncomp_fp32", 0.0),

        # --- Group 2: 4-Axis Local Mechanism & Diverse Resolution/Fusion Ablations @ 64 KiB (21 arms) ---
        # Routing (compare against default top2 in Group 3/4)
        _a("hyb_k16_b4_gptq_64k_near",    "g2_routing", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, routing="nearest"),
        _a("hyb_k16_b4_gptq_64k_minall",  "g2_routing", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, routing="min_all"),
        _a("s784_k16_b4_gptq_64k_near",   "g2_routing", "1s_784", (1,),   (16,),   4, "gptq", 64.0, routing="nearest"),
        _a("s784_k16_b4_gptq_64k_minall", "g2_routing", "1s_784", (1,),   (16,),   4, "gptq", 64.0, routing="min_all"),

        # Diverse Scale Architectures @ 64 KiB
        _a("s392_k8_b4_gptq_64k",         "g2_scale", "1s_392",  (0,),   (8,),    4, "gptq", 64.0),
        _a("s392_k16_b4_gptq_64k",        "g2_scale", "1s_392",  (0,),   (16,),   4, "gptq", 64.0),
        _a("sym_k8_b4_gptq_64k",          "g2_scale", "2s_sym",  (0, 1), (8, 8),  4, "gptq", 64.0, budget_split=(0.40, 0.60)),
        _a("sym_k16_b4_gptq_64k",         "g2_scale", "2s_sym",  (0, 1), (16, 16), 4, "gptq", 64.0, budget_split=(0.40, 0.60)),
        _a("asym_k4_16_b4_gptq_64k",      "g2_scale", "2s_asym", (0, 1), (4, 16), 4, "gptq", 64.0, budget_split=(0.30, 0.70)),
        _a("asym_k4_16_b2_gptq_64k",      "g2_scale", "2s_asym", (0, 1), (4, 16), 2, "gptq", 64.0, budget_split=(0.30, 0.70)),
        _a("hyb_k8_b4_gptq_64k_sp2080",   "g2_scale", "2s_hyb",  (0, 1), (1, 8),  4, "gptq", 64.0, budget_split=(0.20, 0.80)),
        _a("hyb_k16_b4_gptq_64k_sp2080",  "g2_scale", "2s_hyb",  (0, 1), (1, 16), 4, "gptq", 64.0, budget_split=(0.20, 0.80)),

        # Diverse Multi-Scale Fusion Rules @ 64 KiB (2s_hyb K=16, 4-bit GPTQ)
        _a("hyb_k16_b4_gptq_64k_fraw",    "g2_fusion", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, fusion_mode="fuse_raw"),
        _a("hyb_k16_b4_gptq_64k_fdivm",   "g2_fusion", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, fusion_mode="fuse_divm"),
        _a("hyb_k16_b4_gptq_64k_fw2575",  "g2_fusion", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, fusion_mode="fuse_eq", scale_weights=(0.25, 0.75)),
        _a("hyb_k16_b4_gptq_64k_fmax",    "g2_fusion", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, fusion_mode="fuse_max"),
        _a("hyb_k16_b4_gptq_64k_fgeom",   "g2_fusion", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, fusion_mode="fuse_geom"),

        # Mean Compression @ 64 KiB
        _a("hyb_k16_b4_gptq_64k_mufp16",  "g2_mean", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, mean_mode="fp16"),
        _a("hyb_k16_b4_gptq_64k_muldct",  "g2_mean", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, mean_mode="int8_ldct"),

        # Shrinkage & Cluster Calibration @ 64 KiB
        _a("hyb_k16_b4_gptq_64k_noshrink", "g2_reg", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, shrink=False),
        _a("hyb_k16_b4_gptq_64k_calreg",   "g2_reg", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0, cal_mode="cal_reg"),

        # --- Group 3: 2s_hyb Pareto Sweep (16-256 KiB x K x 4/3/2-bit GPTQ/RTN/Oracle) (32 arms) ---
        # 16 KiB (5)
        _a("hyb_k4_b4_gptq_16k",   "g3_hyb_16k", "2s_hyb", (0, 1), (1, 4), 4, "gptq", 16.0),
        _a("hyb_k4_b3_gptq_16k",   "g3_hyb_16k", "2s_hyb", (0, 1), (1, 4), 3, "gptq", 16.0),
        _a("hyb_k4_b2_gptq_16k",   "g3_hyb_16k", "2s_hyb", (0, 1), (1, 4), 2, "gptq", 16.0),
        _a("hyb_k4_b4_rtn_16k",    "g3_hyb_16k", "2s_hyb", (0, 1), (1, 4), 4, "rtn_peak", 16.0),
        _a("hyb_k4_b2_rtn_16k",    "g3_hyb_16k", "2s_hyb", (0, 1), (1, 4), 2, "rtn_peak", 16.0),

        # 32 KiB (5)
        _a("hyb_k4_b4_gptq_32k",   "g3_hyb_32k", "2s_hyb", (0, 1), (1, 4), 4, "gptq", 32.0),
        _a("hyb_k8_b4_gptq_32k",   "g3_hyb_32k", "2s_hyb", (0, 1), (1, 8), 4, "gptq", 32.0),
        _a("hyb_k8_b3_gptq_32k",   "g3_hyb_32k", "2s_hyb", (0, 1), (1, 8), 3, "gptq", 32.0),
        _a("hyb_k8_b2_gptq_32k",   "g3_hyb_32k", "2s_hyb", (0, 1), (1, 8), 2, "gptq", 32.0),
        _a("hyb_k8_b4_rtn_32k",    "g3_hyb_32k", "2s_hyb", (0, 1), (1, 8), 4, "rtn_peak", 32.0),

        # 64 KiB (10)
        _a("hyb_k4_b4_gptq_64k",   "g3_hyb_64k", "2s_hyb", (0, 1), (1, 4),  4, "gptq", 64.0),
        _a("hyb_k8_b4_gptq_64k",   "g3_hyb_64k", "2s_hyb", (0, 1), (1, 8),  4, "gptq", 64.0),
        _a("hyb_k8_b3_gptq_64k",   "g3_hyb_64k", "2s_hyb", (0, 1), (1, 8),  3, "gptq", 64.0),
        _a("hyb_k8_b2_gptq_64k",   "g3_hyb_64k", "2s_hyb", (0, 1), (1, 8),  2, "gptq", 64.0),
        _a("hyb_k16_b4_gptq_64k",  "g3_hyb_64k", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0),
        _a("hyb_k16_b3_gptq_64k",  "g3_hyb_64k", "2s_hyb", (0, 1), (1, 16), 3, "gptq", 64.0),
        _a("hyb_k16_b2_gptq_64k",  "g3_hyb_64k", "2s_hyb", (0, 1), (1, 16), 2, "gptq", 64.0),
        _a("hyb_k16_b4_rtn_64k",   "g3_hyb_64k", "2s_hyb", (0, 1), (1, 16), 4, "rtn_peak", 64.0),
        _a("hyb_k16_b2_rtn_64k",   "g3_hyb_64k", "2s_hyb", (0, 1), (1, 16), 2, "rtn_peak", 64.0),
        _a("hyb_k16_oracle_64k",   "g3_hyb_64k", "2s_hyb", (0, 1), (1, 16), 4, "fp32_oracle", 64.0),

        # 128 KiB (6)
        _a("hyb_k16_b4_gptq_128k", "g3_hyb_128k", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 128.0),
        _a("hyb_k16_b3_gptq_128k", "g3_hyb_128k", "2s_hyb", (0, 1), (1, 16), 3, "gptq", 128.0),
        _a("hyb_k16_b2_gptq_128k", "g3_hyb_128k", "2s_hyb", (0, 1), (1, 16), 2, "gptq", 128.0),
        _a("hyb_k16_b4_rtn_128k",  "g3_hyb_128k", "2s_hyb", (0, 1), (1, 16), 4, "rtn_peak", 128.0),
        _a("hyb_k32_b4_gptq_128k", "g3_hyb_128k", "2s_hyb", (0, 1), (1, 32), 4, "gptq", 128.0),
        _a("hyb_k32_b2_gptq_128k", "g3_hyb_128k", "2s_hyb", (0, 1), (1, 32), 2, "gptq", 128.0),

        # 256 KiB (6)
        _a("hyb_k16_b4_gptq_256k", "g3_hyb_256k", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 256.0),
        _a("hyb_k32_b4_gptq_256k", "g3_hyb_256k", "2s_hyb", (0, 1), (1, 32), 4, "gptq", 256.0),
        _a("hyb_k32_b3_gptq_256k", "g3_hyb_256k", "2s_hyb", (0, 1), (1, 32), 3, "gptq", 256.0),
        _a("hyb_k32_b2_gptq_256k", "g3_hyb_256k", "2s_hyb", (0, 1), (1, 32), 2, "gptq", 256.0),
        _a("hyb_k64_b4_gptq_256k", "g3_hyb_256k", "2s_hyb", (0, 1), (1, 64), 4, "gptq", 256.0),
        _a("hyb_k64_b2_gptq_256k", "g3_hyb_256k", "2s_hyb", (0, 1), (1, 64), 2, "gptq", 256.0),

        # --- Group 4: 1s_784 Direct Comparison vs LocalSubspaceAD-B (18 arms) ---
        _a("s784_k4_b4_gptq_16k",   "g4_s784_16k",  "1s_784", (1,), (4,),  4, "gptq", 16.0),
        _a("s784_k4_b3_gptq_16k",   "g4_s784_16k",  "1s_784", (1,), (4,),  3, "gptq", 16.0),
        _a("s784_k4_b2_gptq_16k",   "g4_s784_16k",  "1s_784", (1,), (4,),  2, "gptq", 16.0),
        _a("s784_k8_b4_gptq_32k",   "g4_s784_32k",  "1s_784", (1,), (8,),  4, "gptq", 32.0),
        _a("s784_k8_b3_gptq_32k",   "g4_s784_32k",  "1s_784", (1,), (8,),  3, "gptq", 32.0),
        _a("s784_k8_b2_gptq_32k",   "g4_s784_32k",  "1s_784", (1,), (8,),  2, "gptq", 32.0),
        _a("s784_k8_b4_gptq_64k",   "g4_s784_64k",  "1s_784", (1,), (8,),  4, "gptq", 64.0),
        _a("s784_k16_b4_gptq_64k",  "g4_s784_64k",  "1s_784", (1,), (16,), 4, "gptq", 64.0),
        _a("s784_k16_b3_gptq_64k",  "g4_s784_64k",  "1s_784", (1,), (16,), 3, "gptq", 64.0),
        _a("s784_k16_b2_gptq_64k",  "g4_s784_64k",  "1s_784", (1,), (16,), 2, "gptq", 64.0),
        _a("s784_k16_b4_rtn_64k",   "g4_s784_64k",  "1s_784", (1,), (16,), 4, "rtn_peak", 64.0),
        _a("s784_k16_oracle_64k",   "g4_s784_64k",  "1s_784", (1,), (16,), 4, "fp32_oracle", 64.0),
        _a("s784_k16_b4_gptq_128k", "g4_s784_128k", "1s_784", (1,), (16,), 4, "gptq", 128.0),
        _a("s784_k32_b4_gptq_128k", "g4_s784_128k", "1s_784", (1,), (32,), 4, "gptq", 128.0),
        _a("s784_k32_b2_gptq_128k", "g4_s784_128k", "1s_784", (1,), (32,), 2, "gptq", 128.0),
        _a("s784_k32_b4_gptq_256k", "g4_s784_256k", "1s_784", (1,), (32,), 4, "gptq", 256.0),
        _a("s784_k64_b4_gptq_256k", "g4_s784_256k", "1s_784", (1,), (64,), 4, "gptq", 256.0),
        _a("s784_k64_b2_gptq_256k", "g4_s784_256k", "1s_784", (1,), (64,), 2, "gptq", 256.0),

        # --- Group 5: 2s_asym (Coarse K_392=4 + Fine K_784=16/32) at 128 & 256 KiB (3 arms) ---
        _a("asym_k4_16_b4_gptq_128k", "g5_asym", "2s_asym", (0, 1), (4, 16), 4, "gptq", 128.0, budget_split=(0.30, 0.70)),
        _a("asym_k4_32_b2_gptq_128k", "g5_asym", "2s_asym", (0, 1), (4, 32), 2, "gptq", 128.0, budget_split=(0.30, 0.70)),
        _a("asym_k4_32_b4_gptq_256k", "g5_asym", "2s_asym", (0, 1), (4, 32), 4, "gptq", 256.0, budget_split=(0.30, 0.70)),
    ]
    return arms


DEV27_ARMS = make_dev27_arms()


def required_ks_for_dev27_arms(arms: list[dict[str, Any]]) -> tuple[tuple[int, ...], tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...]]]:
    k0, k1 = set(), set()
    ns0, ns1 = set(), set()
    for a in arms:
        for s_idx, k_val in zip(a["scales"], a["ks"]):
            if s_idx == 0:
                k0.add(int(k_val))
                if not a.get("shrink", True) and k_val > 1:
                    ns0.add(int(k_val))
            else:
                k1.add(int(k_val))
                if not a.get("shrink", True) and k_val > 1:
                    ns1.add(int(k_val))
    return tuple(sorted(k0)), tuple(sorted(k1)), (tuple(sorted(ns0)), tuple(sorted(ns1)))


# ==============================================================================
# Dataset Download & Helpers (Identical to Tier 5 Dev-27)
# ==============================================================================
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


def compute_pixel_snr(maps: torch.Tensor, masks: np.ndarray) -> float:
    m_np = maps.detach().cpu().numpy().astype(np.float64)
    gt = np.asarray(masks, dtype=bool)
    pos = m_np[gt]
    neg = m_np[~gt]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    return float(pos.mean() / max(neg.mean(), 1e-12))


@torch.no_grad()
def extract_test_tokens_dual_scale(
    test_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
) -> list[torch.Tensor]:
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches

    in_dtype = torch.float16 if device.type == "cuda" else torch.float32
    t392_l, t784_l = [], []
    for b392, b784 in _iter_batches(test_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        lv392 = encoder.forward_intermediates(
            b392.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        t392_l.append((sum(t[0].float() for t in lv392) / float(len(BLOCKS))).to(dtype=in_dtype).cpu())

        lv784 = encoder.forward_intermediates(
            b784.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True,
        )
        t784_l.append((sum(t.float() for t in lv784) / float(len(BLOCKS))).to(dtype=in_dtype).cpu())
    return [torch.cat(t392_l, dim=0), torch.cat(t784_l, dim=0)]


def split_dev27_balanced_2gpus(tasks: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Greedy LPT 2-GPU split by total image count (~8,100 imgs/GPU vs naive 5.4k/10.8k)."""
    bins: list[list[tuple[str, str]]] = [[], []]
    loads = [0, 0]
    for item in sorted(tasks, key=lambda t: DEV27_IMG_COUNTS.get(t, 500), reverse=True):
        idx = 0 if loads[0] <= loads[1] else 1
        bins[idx].append(item)
        loads[idx] += DEV27_IMG_COUNTS.get(item, 500)
    return bins[0], bins[1]


# ==============================================================================
# Core Per-Class Evaluator & Worker
# ==============================================================================
def evaluate_one_dev27_class(
    split: Any,
    fit_bundle: dict[str, Any],
    test_tokens: list[torch.Tensor],
    arms: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    from lasq_ad.metrics import ExtendedLocalization, evaluate_predictions

    dim = int(test_tokens[0].shape[-1])
    hess_cache = HessianCholeskyCache(dim, device)
    evaluator = ExtendedLocalization(split.masks).on_device(device)
    routing_cache: dict[tuple[Any, int], torch.Tensor] = {}
    rows: list[dict[str, Any]] = []

    for arm_cfg in arms:
        bank, meta = build_local_bank(fit_bundle, arm_cfg, hess_cache, device)
        t_sc0 = perf_counter()
        # Exact Dev-27 protocol: upsample -> blur -> fuse -> mtop1p AT (256, 256)
        img_scores, maps = score_local_bank(
            test_tokens, bank, device, out_size=(256, 256), batch_size=16, routing_cache=routing_cache
        )
        score_ms = (perf_counter() - t_sc0) * 1000.0
        snr = compute_pixel_snr(maps, split.masks)

        metrics = evaluate_predictions(
            split.labels, split.masks, img_scores, maps, device,
            evaluator=evaluator, out_size=(256, 256),
        )
        sm_val = metrics.get("small_aupro_05")
        rows.append({
            "dataset": split.dataset,
            "cls": split.category,
            "arm": arm_cfg["arm"],
            "group": arm_cfg["group"],
            "arch": arm_cfg["arch"],
            "scales": "+".join(str(s) for s in arm_cfg["scales"]),
            "ks": "+".join(str(k) for k in arm_cfg["ks"]),
            "bits": int(arm_cfg["bits"]),
            "solver": arm_cfg["solver"],
            "budget_kib": float(arm_cfg["budget_kib"]),
            "routing": arm_cfg["routing"],
            "fusion_mode": arm_cfg["fusion_mode"],
            "scale_weights": "/".join(f"{w:.2f}" for w in arm_cfg["scale_weights"]),
            "mean_mode": arm_cfg["mean_mode"],
            "shrink": int(bool(arm_cfg.get("shrink", True))),
            "cal_mode": arm_cfg.get("cal_mode", "none"),
            "raw_bytes": meta["raw_bytes"],
            "kib": meta["kib"],
            "cols_scale0": meta["cols_scale0"],
            "cols_scale1": meta["cols_scale1"],
            "k_eff_scale0": meta["k_eff_scale0"],
            "k_eff_scale1": meta["k_eff_scale1"],
            "aupro_05_pct": round(100.0 * float(metrics["aupro_05"]), 4),
            "aupro_30_pct": round(100.0 * float(metrics["aupro_30"]), 4),
            "small_aupro_05_pct": round(100.0 * float(sm_val), 4) if sm_val is not None else "",
            "pixel_ap_pct": round(100.0 * float(metrics["pixel_ap"]), 4),
            "pixel_auroc_pct": round(100.0 * float(metrics.get("pixel_auroc", 0.0)), 4),
            "image_auroc_pct": round(100.0 * float(metrics["image_auroc"]), 4),
            "pixel_snr": round(snr, 4),
            "obj_h_gamma": meta["obj_h_gamma"],
            "obj_h_raw": meta["obj_h_raw"],
            "build_energy_ratio": meta["build_energy_ratio"],
            "delta_spec_norm": meta["delta_spec_norm"],
            "sigma_min_uhat": meta["sigma_min_uhat"],
            "orthonorm_fro_err": meta["orthonorm_fro_err"],
            "prop1_delta_lt_1_frac": meta["prop1_delta_lt_1_frac"],
            "prop1_bound_pass_frac": meta["prop1_bound_pass_frac"],
            "prop1_bound_holds": meta["prop1_bound_holds"],
            "encode_ms": meta["encode_ms"],
            "load_ms": meta["load_ms"],
            "score_ms": round(score_ms, 2),
            "n_train": len(split.train_paths),
            "n_test": len(split.test_paths),
        })
        del bank, img_scores, maps

    del routing_cache, hess_cache
    return rows


def run_dev27_worker(
    tasks: list[tuple[str, str]],
    gpu_id: int,
    *,
    out_dir: Path,
    roots: dict[str, Path],
    batch_size: int,
    workers: int,
    no_resume: bool,
    arms: list[dict[str, Any]],
) -> None:
    from lasq_ad.features import load_dinov2_encoder
    from experiments.datasets.mvtec_visa import load_mvtec_category, load_visa_category

    out_dir.mkdir(parents=True, exist_ok=True)
    worker_tmp = DEV27_WORK_TMP / f"gpu{max(gpu_id, 0)}"
    worker_tmp.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available() and gpu_id >= 0:
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    tag = f"[GPU{max(gpu_id, 0)}]"
    k0_req, k1_req, noshrink_req = required_ks_for_dev27_arms(arms)
    encoder = load_dinov2_encoder(arch="b14", device=device, max_block=8)

    for idx, (ds, cat) in enumerate(tasks, 1):
        ckpt = out_dir / "checkpoints" / ds / f"{cat}.json"
        if not no_resume and ckpt.is_file():
            print(f"{tag} [{idx}/{len(tasks)}] {ds}/{cat}: resumed", flush=True)
            continue

        t0 = perf_counter()
        split = (
            load_mvtec_category(roots[ds], cat, mask_size=(256, 256))
            if ds == "mvtec_ad"
            else load_visa_category(roots[ds], cat, mask_size=(256, 256))
        )
        print(
            f"{tag} [{idx}/{len(tasks)}] {ds}/{cat} "
            f"(train={len(split.train_paths)}, test={len(split.test_paths)}) ...",
            flush=True,
        )
        fit_bundle = fit_multiscale_local_models(
            split.train_paths,
            encoder,
            device,
            k_values_per_scale=(k0_req, k1_req),
            tmp_dir=worker_tmp,
            batch_size=batch_size,
            workers=workers,
            shrink_n0=DEFAULT_SHRINK_N0,
            include_noshrink_ks=noshrink_req,
            seed=0,
        )
        test_tokens = extract_test_tokens_dual_scale(
            split.test_paths, encoder, device, batch_size=batch_size, workers=workers
        )
        rows = evaluate_one_dev27_class(split, fit_bundle, test_tokens, arms, device)
        elapsed_s = perf_counter() - t0
        atomic_write_json(ckpt, {
            "dataset": ds,
            "category": cat,
            "elapsed_s": round(elapsed_s, 2),
            "fit_times_s": fit_bundle["fit_times_s"],
            "rows": rows,
        })

        rm = {r["arm"]: r for r in rows}
        print(
            f"{tag}   done {ds}/{cat} ({elapsed_s:.1f}s) | "
            f"Glob64={rm['glob_2s_gptq4_64k']['aupro_05_pct']:.2f} "
            f"Hyb64(K16,4b)={rm['hyb_k16_b4_gptq_64k']['aupro_05_pct']:.2f} "
            f"Hyb64(K16,2b)={rm['hyb_k16_b2_gptq_64k']['aupro_05_pct']:.2f} "
            f"RTN4={rm['hyb_k16_b4_rtn_64k']['aupro_05_pct']:.2f} "
            f"Hyb256(K32,4b)={rm['hyb_k32_b4_gptq_256k']['aupro_05_pct']:.2f}",
            flush=True,
        )
        del fit_bundle, test_tokens, split, rows
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del encoder
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ==============================================================================
# Aggregation, Parity, Paired Stats, & Stage 2 Auto-Recommendation
# ==============================================================================
def _dev27_macro(rows: list[dict[str, Any]], arm: str) -> dict[str, float]:
    sub = [r for r in rows if r["arm"] == arm]
    mv = [r for r in sub if r["dataset"] == "mvtec_ad"]
    vs = [r for r in sub if r["dataset"] == "visa"]

    def _m(key: str) -> float:
        parts = []
        if mv:
            parts.append(float(np.mean([float(r[key]) for r in mv])))
        if vs:
            parts.append(float(np.mean([float(r[key]) for r in vs])))
        return float(np.mean(parts)) if parts else 0.0

    return {
        "n_classes": len(sub),
        "kib": round(_m("kib"), 2),
        "aupro_05_pct": round(_m("aupro_05_pct"), 3),
        "aupro_30_pct": round(_m("aupro_30_pct"), 3),
        "pixel_ap_pct": round(_m("pixel_ap_pct"), 3),
        "image_auroc_pct": round(_m("image_auroc_pct"), 3),
        "pixel_snr": round(_m("pixel_snr"), 3),
        "build_energy_ratio": round(_m("build_energy_ratio"), 3),
        "sigma_min_uhat": round(_m("sigma_min_uhat"), 4),
        "prop1_pass_frac": round(_m("prop1_bound_pass_frac"), 4),
        "encode_ms": round(_m("encode_ms"), 2),
        "load_ms": round(_m("load_ms"), 2),
        "score_ms": round(_m("score_ms"), 2),
        "mvtec_aupro_05": round(float(np.mean([float(r["aupro_05_pct"]) for r in mv])), 3) if mv else 0.0,
        "visa_aupro_05": round(float(np.mean([float(r["aupro_05_pct"]) for r in vs])), 3) if vs else 0.0,
    }


def _paired_diff(rows: list[dict[str, Any]], arm_a: str, arm_b: str, metric: str = "aupro_05_pct") -> np.ndarray | None:
    ma = {(r["dataset"], r["cls"]): float(r[metric]) for r in rows if r["arm"] == arm_a}
    mb = {(r["dataset"], r["cls"]): float(r[metric]) for r in rows if r["arm"] == arm_b}
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    if len(keys) < 2:
        return None
    return np.array([ma[k] - mb[k] for k in keys], dtype=np.float64)


def build_outputs_dev27(out_dir: Path, out_zip: Path, arms: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    ckpt_root = out_dir / "checkpoints"
    if ckpt_root.is_dir():
        for p in sorted(ckpt_root.rglob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            rows.extend(data.get("rows", []))

    # Write per_class.csv
    csv_path = out_dir / "per_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DEV27_CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in DEV27_CSV_COLS})

    arm_stats = {a["arm"]: _dev27_macro(rows, a["arm"]) for a in arms}

    # Parity check
    parity = {}
    for k_arm, exp_val in EXPECTED_DEV27_PARITY.items():
        obs = arm_stats.get(k_arm, {}).get("aupro_05_pct", 0.0)
        parity[k_arm] = {"observed": obs, "expected": exp_val, "delta_pp": round(obs - exp_val, 3)}

    # Key paired statistical families
    families: dict[str, dict[str, Any]] = {}
    contrast_defs = {
        "gptq_vs_rtn_and_oracle": [
            ("hyb_16k_b4_gptq_vs_rtn",  "hyb_k4_b4_gptq_16k",   "hyb_k4_b4_rtn_16k"),
            ("hyb_16k_b2_gptq_vs_rtn",  "hyb_k4_b2_gptq_16k",   "hyb_k4_b2_rtn_16k"),
            ("hyb_64k_b4_gptq_vs_rtn",  "hyb_k16_b4_gptq_64k",  "hyb_k16_b4_rtn_64k"),
            ("hyb_64k_b2_gptq_vs_rtn",  "hyb_k16_b2_gptq_64k",  "hyb_k16_b2_rtn_64k"),
            ("hyb_64k_b4_gptq_vs_ora",  "hyb_k16_b4_gptq_64k",  "hyb_k16_oracle_64k"),
            ("s784_64k_b4_gptq_vs_rtn", "s784_k16_b4_gptq_64k", "s784_k16_b4_rtn_64k"),
            ("hyb_128k_b4_gptq_vs_rtn", "hyb_k16_b4_gptq_128k", "hyb_k16_b4_rtn_128k"),
        ],
        "routing_and_mechanism": [
            ("hyb_top2_vs_nearest",  "hyb_k16_b4_gptq_64k",  "hyb_k16_b4_gptq_64k_near"),
            ("hyb_top2_vs_minall",   "hyb_k16_b4_gptq_64k",  "hyb_k16_b4_gptq_64k_minall"),
            ("s784_top2_vs_minall",  "s784_k16_b4_gptq_64k", "s784_k16_b4_gptq_64k_minall"),
            ("fuse_eq_vs_raw",       "hyb_k16_b4_gptq_64k",  "hyb_k16_b4_gptq_64k_fraw"),
            ("int8res_vs_fp16mean",  "hyb_k16_b4_gptq_64k",  "hyb_k16_b4_gptq_64k_mufp16"),
            ("shrink_vs_noshrink",   "hyb_k16_b4_gptq_64k",  "hyb_k16_b4_gptq_64k_noshrink"),
        ],
        "local_vs_global_frontier": [
            ("hyb_16k_b2_vs_glob16k",   "hyb_k4_b2_gptq_16k",   "glob_2s_gptq4_16k"),
            ("hyb_64k_k8b4_vs_glob64k", "hyb_k8_b4_gptq_64k",   "glob_2s_gptq4_64k"),
            ("hyb_64k_k16b2_vs_glob64k","hyb_k16_b2_gptq_64k",  "glob_2s_gptq4_64k"),
            ("hyb_128k_k16_vs_glob128k","hyb_k16_b4_gptq_128k", "glob_2s_gptq4_128k"),
            ("hyb_256k_k32_vs_glob256k","hyb_k32_b4_gptq_256k", "glob_2s_gptq4_256k"),
        ],
    }
    for fam_name, pairs in contrast_defs.items():
        diffs = {}
        for cname, a1, a2 in pairs:
            d = _paired_diff(rows, a1, a2, "aupro_05_pct")
            if d is not None:
                diffs[cname] = d
        if diffs:
            families[fam_name] = paired_stats_family(diffs)

    # Auto-recommend Stage 2 Real-IAD hyperparameters from Dev-27 ablations
    def _pick_best(cands: list[tuple[str, str]]) -> str:
        return max(cands, key=lambda kv: arm_stats.get(kv[1], {}).get("aupro_05_pct", -1e9))[0]

    rec_routing = _pick_best([
        ("top2", "hyb_k16_b4_gptq_64k"),
        ("nearest", "hyb_k16_b4_gptq_64k_near"),
        ("min_all", "hyb_k16_b4_gptq_64k_minall"),
    ])
    rec_fusion = _pick_best([
        ("fuse_eq", "hyb_k16_b4_gptq_64k"),
        ("fuse_divm", "hyb_k16_b4_gptq_64k_fdivm"),
        ("fuse_max", "hyb_k16_b4_gptq_64k_fmax"),
        ("fuse_geom", "hyb_k16_b4_gptq_64k_fgeom"),
    ])
    rec_mean = _pick_best([
        ("int8_res", "hyb_k16_b4_gptq_64k"),
        ("int8_ldct", "hyb_k16_b4_gptq_64k_muldct"),
        ("fp16", "hyb_k16_b4_gptq_64k_mufp16"),
    ])
    rec_shrink = (
        arm_stats.get("hyb_k16_b4_gptq_64k", {}).get("aupro_05_pct", 0.0)
        >= arm_stats.get("hyb_k16_b4_gptq_64k_noshrink", {}).get("aupro_05_pct", -1e9)
    )
    stage2_rec = {
        "routing": rec_routing,
        "fusion_mode": rec_fusion,
        "mean_mode": rec_mean,
        "shrink": bool(rec_shrink),
        "cal_mode": "cal_reg" if (
            arm_stats.get("hyb_k16_b4_gptq_64k_calreg", {}).get("aupro_05_pct", -1e9)
            > arm_stats.get("hyb_k16_b4_gptq_64k", {}).get("aupro_05_pct", 0.0) + 0.3
        ) else "none",
        "scale_weights": [0.25, 0.75] if (
            arm_stats.get("hyb_k16_b4_gptq_64k_fw2575", {}).get("aupro_05_pct", -1e9)
            > arm_stats.get("hyb_k16_b4_gptq_64k", {}).get("aupro_05_pct", 0.0) + 0.3
        ) else [0.4, 0.6],
        "source": "auto_selected_from_dev27",
    }
    atomic_write_json(out_dir / "stage2_recommended_config.json", stage2_rec)

    summary = {
        "wall_min": round(wall_s / 60.0, 2),
        "n_rows": len(rows),
        "n_arms": len(arms),
        "parity": parity,
        "stage2_recommended": stage2_rec,
        "arms": arm_stats,
        "contrasts": families,
        "env": {"python": platform.python_version(), "torch": torch.__version__},
    }
    atomic_write_json(out_dir / "summary.json", summary)

    # Human-readable Markdown summary
    md = [
        "# Local-Subspace LASQ-AD — Stage 1 Dev-27 Summary",
        f"- Wall time: **{summary['wall_min']} min** | Rows: **{len(rows)}** | Arms: **{len(arms)}**",
        f"- Recommended Stage 2 config: `{json.dumps(stage2_rec)}`",
        "",
        "## Parity Check",
        "| Arm | Observed | Expected | Delta (pp) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for k_arm, p in parity.items():
        md.append(f"| `{k_arm}` | {p['observed']:.3f} | {p['expected']:.2f} | {p['delta_pp']:+.3f} |")

    md += [
        "",
        "## All Arms (Dev-27 Equal-Dataset Macro)",
        "| Group | Arm | KiB | AUPRO@5 | MVTec | VisA | Pix.AP | I-AUC | Ratio | Prop1 | Enc(ms) | Score(ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in arms:
        st = arm_stats[a["arm"]]
        md.append(
            f"| `{a['group']}` | `{a['arm']}` | {st['kib']:.1f} | **{st['aupro_05_pct']:.2f}** | "
            f"{st['mvtec_aupro_05']:.2f} | {st['visa_aupro_05']:.2f} | {st['pixel_ap_pct']:.2f} | "
            f"{st['image_auroc_pct']:.2f} | {st['build_energy_ratio']:.2f}x | {st['prop1_pass_frac']*100:.0f}% | "
            f"{st['encode_ms']:.1f} | {st['score_ms']:.1f} |"
        )

    md += ["", "## Paired Class-Level Contrasts (Wilcoxon + Holm, ±0.50 pp)"]
    for fam_name, res in families.items():
        md.append(f"\n### {fam_name}")
        md.append("| Contrast | Delta (pp) | 95% CI | Won | p_holm | Verdict |")
        md.append("| :--- | ---: | :--- | ---: | ---: | :--- |")
        for cname, st in res.items():
            md.append(
                f"| `{cname}` | {st['delta_pp']:+.2f} | [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] | "
                f"{st['won']}/{st['total']} | {st['p_holm']:.4f} | **{st['verdict'].upper()}** |"
            )

    atomic_write_text(out_dir / "summary.md", "\n".join(md) + "\n")

    # Zip output bundle
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in sorted(out_dir.rglob("*")):
            if fpath.is_file():
                zf.write(fpath, fpath.relative_to(out_dir).as_posix())
    return summary


# ==============================================================================
# Synthetic Self-Test (CPU/GPU, Zero Network, Verifies ALL 87 Arms!)
# ==============================================================================
def run_dev27_self_test(repo_dir_override: Path | None, out_dir: Path, out_zip: Path) -> int:
    t0 = perf_counter()
    ensure_deps_and_repo(repo_dir_override, install_deps=False)
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    print(f"[SELF-TEST] Running core unit tests on {dev} ...", flush=True)
    ut = run_core_unit_tests(dev)
    print(f"[SELF-TEST] Core unit tests: {ut}", flush=True)

    # Synthetic full-dimension D=768 test verifying ALL 87 Dev-27 arms (packing, budgets, Prop 1, scoring)!
    d = 768
    n_train, n_test = 12, 8
    p0, p1 = 16, 64  # small 4x4 and 8x8 grids for fast CPU/GPU execution while keeping exact D=768!
    rng = np.random.default_rng(7)
    torch.manual_seed(7)

    # Generate clustered synthetic normal tokens in R^768 (4 distinct clusters + low-rank structure)
    centers = torch.randn((4, d), dtype=torch.float32) * 1.5
    basis = torch.linalg.qr(torch.randn((d, 64)), mode="reduced")[0]

    def _gen_toks(n_img: int, p_cnt: int, with_defect: bool = False) -> torch.Tensor:
        out = torch.empty((n_img, p_cnt, d), dtype=torch.float16)
        for i in range(n_img):
            cid = torch.randint(0, 4, (p_cnt,))
            z = centers[cid] + (torch.randn((p_cnt, 64)) @ basis.T) * 0.4 + torch.randn((p_cnt, d)) * 0.05
            if with_defect and i >= n_img // 2:
                z[0 : max(2, p_cnt // 8)] += torch.randn((max(2, p_cnt // 8), d)) * 1.2
            out[i] = z.half()
        return out

    train_toks = [_gen_toks(n_train, p0), _gen_toks(n_train, p1)]
    test_toks = [_gen_toks(n_test, p0, with_defect=True), _gen_toks(n_test, p1, with_defect=True)]

    k0_req, k1_req, noshrink_req = required_ks_for_dev27_arms(DEV27_ARMS)
    # Keep min_cluster_size small for tiny synthetic 12-img set
    tmp_test = out_dir / "_selftest_tmp"
    fit_bundle = fit_multiscale_local_models(
        [], None, dev,  # type: ignore[arg-type]
        k_values_per_scale=(k0_req, k1_req),
        tmp_dir=tmp_test,
        min_cluster_size=2,
        n_kmeans=2000,
        include_noshrink_ks=noshrink_req,
        seed=0,
        preextracted_train_tokens=train_toks,
    )

    # Verify memmaps were cleaned up
    leftover = list(tmp_test.glob("*.f16")) if tmp_test.exists() else []
    assert not leftover, f"Leftover memmap files: {leftover}"

    # Fake split object matching mvtec_visa CategorySplit interface
    class _FakeSplit:
        dataset = "mvtec_ad"
        category = "synthetic_cls"
        train_paths = [Path(f"tr_{i}.png") for i in range(n_train)]
        test_paths = [Path(f"te_{i}.png") for i in range(n_test)]
        labels = np.array([0] * (n_test // 2) + [1] * (n_test - n_test // 2), dtype=np.int64)
        masks = np.zeros((n_test, 256, 256), dtype=np.uint8)
        masks[n_test // 2 :, 10:40, 10:40] = 1

    print(f"[SELF-TEST] Evaluating ALL {len(DEV27_ARMS)} Dev-27 arms at D=768 ...", flush=True)
    rows = evaluate_one_dev27_class(_FakeSplit(), fit_bundle, test_toks, DEV27_ARMS, dev)
    assert len(rows) == len(DEV27_ARMS)
    for r in rows:
        if r["solver"] not in ("fp32_oracle", "uncomp_fp32"):
            assert r["raw_bytes"] <= int(round(r["budget_kib"] * 1024)), f"Overflow: {r['arm']}"
            assert r["prop1_bound_holds"] == 1, f"Prop1 failed: {r['arm']} ({r['prop1_bound_pass_frac']})"
        assert np.isfinite(r["aupro_05_pct"]) and np.isfinite(r["build_energy_ratio"])

    atomic_write_json(out_dir / "checkpoints" / "mvtec_ad" / "synthetic_cls.json", {"rows": rows})
    summary = build_outputs_dev27(out_dir, out_zip, DEV27_ARMS, perf_counter() - t0)
    print(
        f"[SELF-TEST] PASS! {len(rows)}/{len(DEV27_ARMS)} arms verified (100% within byte budget, "
        f"100% Prop 1 holds) in {perf_counter() - t0:.1f}s -> {out_zip}",
        flush=True,
    )
    return 0


# ==============================================================================


# ==============================================================================
# PART 3: Stage 2 — Real-IAD 6-Shard Runner (35 Arms, 30 Classes, 5 Views)
# ==============================================================================
# Exact 6 balanced shards of all 30 Real-IAD classes
REALIAD_SHARDS: dict[int, tuple[str, ...]] = {
    1: ("tape", "fire_hood", "toy_brick", "end_cap", "plastic_plug"),
    2: ("regulator", "vcpill", "woodstick", "toothbrush", "wooden_beads"),
    3: ("eraser", "sim_card_set", "toy", "transistor1", "usb_adaptor"),
    4: ("mounts", "terminalblock", "plastic_nut", "pcb", "u_block"),
    5: ("rolled_strip_base", "usb", "bottle_cap", "zipper", "button_battery"),
    6: ("mint", "porcelain_doll", "phone_battery", "switch", "audiojack"),
}
ALL_REALIAD_CLASSES: tuple[str, ...] = tuple(c for s in range(1, 7) for c in REALIAD_SHARDS[s])

EXPECTED_REALIAD_PARITY = {
    "glob_2s_gptq4_64k": {"aupro_05_pct": 89.15, "pixel_ap_pct": 40.14, "image_auroc_pct": 87.56},
    "glob_2s_gptq4_16k": {"aupro_05_pct": 81.90, "pixel_ap_pct": 29.45, "image_auroc_pct": 83.24},
}

DEFAULT_STAGE2_CONFIG: dict[str, Any] = {
    "routing": "top2",
    "fusion_mode": "fuse_eq",
    "mean_mode": "int8_res",
    "shrink": True,
    "cal_mode": "none",
    "scale_weights": [0.4, 0.6],
}

REALIAD_CSV_COLS = [
    "cls", "shard", "arm", "group", "arch", "scales", "ks",
    "bits", "solver", "budget_kib", "routing", "fusion_mode", "scale_weights",
    "mean_mode", "shrink", "cal_mode",
    "raw_bytes", "kib", "shared_mib",
    "cols_scale0", "cols_scale1", "k_eff_scale0", "k_eff_scale1",
    "aupro_05_pct", "aupro_30_pct", "small_aupro_05_pct",
    "pixel_ap_pct", "pixel_auroc_pct", "image_auroc_pct",
    "obj_h_gamma", "obj_h_raw", "build_energy_ratio",
    "delta_spec_norm", "sigma_min_uhat", "orthonorm_fro_err",
    "prop1_delta_lt_1_frac", "prop1_bound_pass_frac", "prop1_bound_holds",
    "max_map_val", "encode_ms", "load_ms", "n_train", "n_test", "n_anom_without_mask",
]


# ==============================================================================
# Stage 2 Real-IAD Locked Arm Matrix (31 Arms, All 4/3/2-Bit, 16-256 KiB)
# ==============================================================================
def make_realiad_arms(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    routing = str(cfg.get("routing", "top2"))
    alt_routing = "nearest" if routing == "top2" else "top2"
    fusion_mode = str(cfg.get("fusion_mode", "fuse_eq"))
    mean_mode = str(cfg.get("mean_mode", "int8_res"))
    shrink = bool(cfg.get("shrink", True))
    cal_mode = str(cfg.get("cal_mode", "none"))
    sw2 = tuple(float(x) for x in cfg.get("scale_weights", [0.4, 0.6]))

    def _a(
        arm: str,
        group: str,
        arch: str,
        scales: tuple[int, ...],
        ks: tuple[int, ...],
        bits: int,
        solver: str,
        budget_kib: float,
        *,
        r_override: str | None = None,
        f_override: str | None = None,
        m_override: str | None = None,
        budget_split: tuple[float, float] = (0.30, 0.70),
        sw_override: tuple[float, ...] | None = None,
        cal_override: str | None = None,
    ) -> dict[str, Any]:
        return {
            "arm": arm,
            "group": group,
            "arch": arch,
            "scales": scales,
            "ks": ks,
            "bits": bits,
            "solver": solver,
            "budget_kib": float(budget_kib),
            "routing": r_override if r_override is not None else routing,
            "fusion_mode": f_override if f_override is not None else fusion_mode,
            "scale_weights": sw_override if sw_override is not None else (sw2 if len(scales) == 2 else (1.0,)),
            "budget_split": budget_split,
            "mean_mode": m_override if m_override is not None else mean_mode,
            "shrink": shrink,
            "cal_mode": cal_override if cal_override is not None else cal_mode,
        }

    return [
        # --- Global K=1 Parity & Reference Anchors (4 arms) ---
        _a("glob_2s_gptq4_16k",   "g0_global", "glob_2s", (0, 1), (1, 1), 4, "gptq", 16.0,
           r_override="nearest", f_override="fuse_raw", m_override="fp16", budget_split=(0.5, 0.5), sw_override=(0.4, 0.6), cal_override="none"),
        _a("glob_2s_gptq4_64k",   "g0_global", "glob_2s", (0, 1), (1, 1), 4, "gptq", 64.0,
           r_override="nearest", f_override="fuse_raw", m_override="fp16", budget_split=(0.5, 0.5), sw_override=(0.4, 0.6), cal_override="none"),
        _a("glob_2s_gptq4_256k",  "g0_global", "glob_2s", (0, 1), (1, 1), 4, "gptq", 256.0,
           r_override="nearest", f_override="fuse_raw", m_override="fp16", budget_split=(0.5, 0.5), sw_override=(0.4, 0.6), cal_override="none"),
        _a("glob_1s784_gptq4_64k", "g0_global", "1s_784", (1,),   (1,),   4, "gptq", 64.0,
           r_override="nearest", f_override="fuse_raw", m_override="fp16", cal_override="none"),

        # --- 2s_hyb Full Rate-Quality Frontier 16-256 KiB x 4/3/2-bit + RTN + Oracle (17 arms) ---
        # 16 KiB (4)
        _a("hyb_k4_b4_gptq_16k",   "g1_hyb_16k",  "2s_hyb", (0, 1), (1, 4),  4, "gptq", 16.0),
        _a("hyb_k4_b3_gptq_16k",   "g1_hyb_16k",  "2s_hyb", (0, 1), (1, 4),  3, "gptq", 16.0),
        _a("hyb_k4_b2_gptq_16k",   "g1_hyb_16k",  "2s_hyb", (0, 1), (1, 4),  2, "gptq", 16.0),
        _a("hyb_k4_b2_rtn_16k",    "g1_hyb_16k",  "2s_hyb", (0, 1), (1, 4),  2, "rtn_peak", 16.0),
        # 32 KiB (3)
        _a("hyb_k8_b4_gptq_32k",   "g1_hyb_32k",  "2s_hyb", (0, 1), (1, 8),  4, "gptq", 32.0),
        _a("hyb_k8_b3_gptq_32k",   "g1_hyb_32k",  "2s_hyb", (0, 1), (1, 8),  3, "gptq", 32.0),
        _a("hyb_k8_b2_gptq_32k",   "g1_hyb_32k",  "2s_hyb", (0, 1), (1, 8),  2, "gptq", 32.0),
        # 64 KiB (8)
        _a("hyb_k8_b4_gptq_64k",   "g1_hyb_64k",  "2s_hyb", (0, 1), (1, 8),  4, "gptq", 64.0),
        _a("hyb_k8_b2_gptq_64k",   "g1_hyb_64k",  "2s_hyb", (0, 1), (1, 8),  2, "gptq", 64.0),
        _a("hyb_k16_b4_gptq_64k",  "g1_hyb_64k",  "2s_hyb", (0, 1), (1, 16), 4, "gptq", 64.0),
        _a("hyb_k16_b3_gptq_64k",  "g1_hyb_64k",  "2s_hyb", (0, 1), (1, 16), 3, "gptq", 64.0),
        _a("hyb_k16_b2_gptq_64k",  "g1_hyb_64k",  "2s_hyb", (0, 1), (1, 16), 2, "gptq", 64.0),
        _a("hyb_k16_b4_rtn_64k",   "g1_hyb_64k",  "2s_hyb", (0, 1), (1, 16), 4, "rtn_peak", 64.0),
        _a("hyb_k16_b2_rtn_64k",   "g1_hyb_64k",  "2s_hyb", (0, 1), (1, 16), 2, "rtn_peak", 64.0),
        _a("hyb_k16_oracle_64k",   "g1_hyb_64k",  "2s_hyb", (0, 1), (1, 16), 4, "fp32_oracle", 64.0),
        # 128 KiB (3)
        _a("hyb_k16_b4_gptq_128k", "g1_hyb_128k", "2s_hyb", (0, 1), (1, 16), 4, "gptq", 128.0),
        _a("hyb_k16_b2_gptq_128k", "g1_hyb_128k", "2s_hyb", (0, 1), (1, 16), 2, "gptq", 128.0),
        _a("hyb_k32_b4_gptq_128k", "g1_hyb_128k", "2s_hyb", (0, 1), (1, 32), 4, "gptq", 128.0),
        # 256 KiB (3) -> wait: 4+3+8+3+3 = 21 hyb arms!
        _a("hyb_k32_b4_gptq_256k", "g1_hyb_256k", "2s_hyb", (0, 1), (1, 32), 4, "gptq", 256.0),
        _a("hyb_k32_b2_gptq_256k", "g1_hyb_256k", "2s_hyb", (0, 1), (1, 32), 2, "gptq", 256.0),
        _a("hyb_k64_b4_gptq_256k", "g1_hyb_256k", "2s_hyb", (0, 1), (1, 64), 4, "gptq", 256.0),

        # --- 1s_784 Direct Comparison vs LocalSubspaceAD-B (6 arms) ---
        _a("s784_k4_b4_gptq_16k",   "g2_s784", "1s_784", (1,), (4,),  4, "gptq", 16.0),
        _a("s784_k8_b4_gptq_32k",   "g2_s784", "1s_784", (1,), (8,),  4, "gptq", 32.0),
        _a("s784_k16_b4_gptq_64k",  "g2_s784", "1s_784", (1,), (16,), 4, "gptq", 64.0),
        _a("s784_k16_b2_gptq_64k",  "g2_s784", "1s_784", (1,), (16,), 2, "gptq", 64.0),
        _a("s784_k32_b4_gptq_128k", "g2_s784", "1s_784", (1,), (32,), 4, "gptq", 128.0),
        _a("s784_k64_b4_gptq_256k", "g2_s784", "1s_784", (1,), (64,), 4, "gptq", 256.0),

        # --- Diverse Architecture & OOD Mechanism Checks on Real-IAD (4 arms) ---
        _a("asym_k4_16_b4_gptq_64k",      "g3_extra", "2s_asym", (0, 1), (4, 16), 4, "gptq", 64.0,  budget_split=(0.30, 0.70)),
        _a("asym_k4_32_b4_gptq_256k",     "g3_extra", "2s_asym", (0, 1), (4, 32), 4, "gptq", 256.0, budget_split=(0.30, 0.70)),
        _a("sym_k8_b4_gptq_64k",          "g3_extra", "2s_sym",  (0, 1), (8, 8),  4, "gptq", 64.0,  budget_split=(0.40, 0.60)),
        _a("hyb_k16_b4_gptq_64k_altroute","g3_extra", "2s_hyb",  (0, 1), (1, 16), 4, "gptq", 64.0,  r_override=alt_routing),
    ]


def required_ks_for_realiad_arms(arms: list[dict[str, Any]]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    k0, k1 = set(), set()
    for a in arms:
        for s_idx, k_val in zip(a["scales"], a["ks"]):
            (k0 if s_idx == 0 else k1).add(int(k_val))
    return tuple(sorted(k0)), tuple(sorted(k1))


def find_realiad_local() -> Path | None:
    if not INPUT_ROOT.is_dir():
        return None
    skip = {"train", "test", "ground_truth", "images", "masks", "ok", "ng"}
    q = [(INPUT_ROOT, 0)]
    while q:
        cur, d = q.pop(0)
        if (cur / "realiad_jsons").is_dir() or (cur / "realiad_1024").is_dir():
            return cur
        if d < 4:
            try:
                for ch in sorted(cur.iterdir()):
                    if ch.is_dir() and ch.name.lower() not in skip:
                        q.append((ch, d + 1))
            except OSError:
                pass
    return None


def shard_of_category(cat: str) -> int:
    for s_id, cats in REALIAD_SHARDS.items():
        if cat in cats:
            return s_id
    return 0


# ==============================================================================
# Ultra-Low-RAM Streaming Test Scoring (224x224 Blur -> 256x256 FP16 Hist)
# ==============================================================================
@torch.no_grad()
def score_realiad_local_streaming(
    test_paths: list[Path],
    labels: np.ndarray,
    masks: np.ndarray,
    encoder: torch.nn.Module | None,
    banks: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
    chunk_size: int = 64,
    preextracted_test_tokens: list[torch.Tensor] | None = None,
) -> dict[str, dict[str, Any]]:
    """Single-pass chunked extraction (chunk_size=64 keeps Colab Free RAM < 5.5 GiB!) ->
    score all arms at 224x224 -> bilinear upsample to 256x256 -> update FP16 histograms."""
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches

    in_dtype = torch.float16 if device.type == "cuda" else torch.float32
    arm_names = list(banks.keys())
    hist_ev = StreamingFP16HistEvaluator(labels, masks, arm_names, device=device)
    eval_size = hist_ev.eval_size

    n_test = len(labels)
    for start in range(0, n_test, chunk_size):
        end = min(n_test, start + chunk_size)
        if preextracted_test_tokens is not None:
            toks = [preextracted_test_tokens[0][start:end], preextracted_test_tokens[1][start:end]]
        else:
            assert encoder is not None
            chunk_paths = test_paths[start:end]
            t392_l, t784_l = [], []
            for b392, b784 in _iter_batches(chunk_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
                lv392 = encoder.forward_intermediates(
                    b392.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
                    indices=list(BLOCKS), norm=False, stop_early=True,
                    output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
                )
                t392_l.append((sum(t[0].float() for t in lv392) / float(len(BLOCKS))).to(dtype=in_dtype).cpu())

                lv784 = encoder.forward_intermediates(
                    b784.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
                    indices=list(BLOCKS), norm=False, stop_early=True,
                    output_fmt="NLC", intermediates_only=True,
                )
                t784_l.append((sum(t.float() for t in lv784) / float(len(BLOCKS))).to(dtype=in_dtype).cpu())
            toks = [torch.cat(t392_l, dim=0), torch.cat(t784_l, dim=0)]
            del t392_l, t784_l

        # Share centroid routing indices across all arms within this chunk!
        routing_cache: dict[tuple[Any, int], torch.Tensor] = {}
        chunk_scores: dict[str, np.ndarray] = {}
        chunk_maps16_dev: dict[str, torch.Tensor] = {}
        chunk_maxes: dict[str, float] = {}

        for arm in arm_names:
            # Exact Real-IAD protocol: blur + fuse + mtop1p AT (224, 224)
            s, m = score_local_bank(
                toks, banks[arm], device, out_size=(224, 224), batch_size=chunk_size, routing_cache=routing_cache
            )
            chunk_scores[arm] = s.float().cpu().numpy().astype(np.float32)
            if (int(m.shape[-2]), int(m.shape[-1])) != eval_size:
                m = F.interpolate(m[:, None].float(), size=eval_size, mode="bilinear", align_corners=False)[:, 0]
            max_v = float(m.amax().item()) if m.numel() > 0 else 0.0
            chunk_maxes[arm] = max_v
            if max_v >= 60000.0:
                print(f"[WARN] Arm {arm} hit high map value {max_v:.1f} (approaching FP16 limit 65000)", flush=True)
            chunk_maps16_dev[arm] = m.clamp(min=-65000.0, max=65000.0).to(torch.float16)

        hist_ev.update_chunk_tensors(start, end, chunk_scores, chunk_maps16_dev, chunk_maxes)
        del toks, routing_cache, chunk_scores, chunk_maps16_dev, chunk_maxes

    return {arm: hist_ev.finalize_arm(arm) for arm in arm_names}


def _make_realiad_row(
    cls: str,
    spec: dict[str, Any],
    meta: dict[str, Any],
    ev: dict[str, Any],
    shared_mib: float,
    n_train: int,
    n_test: int,
) -> dict[str, Any]:
    sm = ev.get("small_aupro_05")
    return {
        "cls": cls,
        "shard": shard_of_category(cls),
        "arm": spec["arm"],
        "group": spec["group"],
        "arch": spec["arch"],
        "scales": "+".join(str(s) for s in spec["scales"]),
        "ks": "+".join(str(k) for k in spec["ks"]),
        "bits": int(spec["bits"]),
        "solver": spec["solver"],
        "budget_kib": float(spec["budget_kib"]),
        "routing": spec["routing"],
        "fusion_mode": spec["fusion_mode"],
        "scale_weights": "/".join(f"{w:.2f}" for w in spec["scale_weights"]),
        "mean_mode": spec["mean_mode"],
        "shrink": int(bool(spec.get("shrink", True))),
        "cal_mode": spec.get("cal_mode", "none"),
        "raw_bytes": meta["raw_bytes"],
        "kib": meta["kib"],
        "shared_mib": round(shared_mib, 3),
        "cols_scale0": meta["cols_scale0"],
        "cols_scale1": meta["cols_scale1"],
        "k_eff_scale0": meta["k_eff_scale0"],
        "k_eff_scale1": meta["k_eff_scale1"],
        "aupro_05_pct": round(float(ev["aupro_05"]) * 100.0, 4),
        "aupro_30_pct": round(float(ev["aupro_30"]) * 100.0, 4),
        "small_aupro_05_pct": round(float(sm) * 100.0, 4) if sm is not None else "",
        "pixel_ap_pct": round(float(ev["pixel_ap"]) * 100.0, 4),
        "pixel_auroc_pct": round(float(ev["pixel_auroc"]) * 100.0, 4),
        "image_auroc_pct": round(float(ev["image_auroc"]) * 100.0, 4),
        "obj_h_gamma": meta["obj_h_gamma"],
        "obj_h_raw": meta["obj_h_raw"],
        "build_energy_ratio": meta["build_energy_ratio"],
        "delta_spec_norm": meta["delta_spec_norm"],
        "sigma_min_uhat": meta["sigma_min_uhat"],
        "orthonorm_fro_err": meta["orthonorm_fro_err"],
        "prop1_delta_lt_1_frac": meta["prop1_delta_lt_1_frac"],
        "prop1_bound_pass_frac": meta["prop1_bound_pass_frac"],
        "prop1_bound_holds": meta["prop1_bound_holds"],
        "max_map_val": ev.get("max_map_val", 0.0),
        "encode_ms": meta["encode_ms"],
        "load_ms": meta["load_ms"],
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_anom_without_mask": int(ev.get("n_anom_without_mask", 0)),
    }


# ==============================================================================
# Worker Loop (Per-Category Download -> Phase A Fit -> Delete Memmaps -> Phase B Test -> Cleanup)
# ==============================================================================
def run_realiad_worker(
    categories: list[str],
    gpu_id: int,
    *,
    out_dir: Path,
    arms: list[dict[str, Any]],
    batch_size: int,
    workers: int,
    chunk_size: int,
    no_resume: bool,
    hf_token_override: str,
) -> None:
    from lasq_ad.features import load_dinov2_encoder
    from experiments.datasets.realiad import (
        cleanup_realiad_category,
        ensure_realiad_jsons,
        load_realiad_category,
        prepare_realiad_category_images,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    worker_tmp = REALIAD_WORK_TMP / f"gpu{max(gpu_id, 0)}"
    worker_tmp.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available() and gpu_id >= 0:
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    tag = f"[GPU{max(gpu_id, 0)}]"
    local_root = find_realiad_local()
    hf_token = get_hf_token(hf_token_override)
    jsons_dir = ensure_realiad_jsons(REALIAD_WORK_TMP / "shared_jsons", local_root=local_root, hf_token=hf_token)

    k0_req, k1_req = required_ks_for_realiad_arms(arms)
    encoder = load_dinov2_encoder(arch="b14", device=device, max_block=8)
    shared_mib = model_param_bytes(encoder) / (1024.0 * 1024.0)

    for idx, cat in enumerate(categories, 1):
        ckpt = out_dir / "checkpoints" / f"{cat}.json"
        if not no_resume and ckpt.is_file():
            print(f"{tag} [{idx}/{len(categories)}] {cat}: resumed from {ckpt}", flush=True)
            continue

        t_cat = perf_counter()
        cat_img_dir, should_cleanup = prepare_realiad_category_images(
            cat, worker_tmp, local_root=local_root, hf_token=hf_token
        )
        try:
            split = load_realiad_category(cat_img_dir, jsons_dir, cat, mask_size=(256, 256))
            n_train = len(split.train_paths)
            n_test = len(split.test_paths)
            print(
                f"{tag} [{idx}/{len(categories)}] {cat} (shard {shard_of_category(cat)}): "
                f"train={n_train}, test={n_test} | {len(arms)} arms",
                flush=True,
            )

            # --- Phase A: Single-pass train memmap -> multi-K local PCA -> memmaps unlinked! ---
            fit_bundle = fit_multiscale_local_models(
                split.train_paths,
                encoder,
                device,
                k_values_per_scale=(k0_req, k1_req),
                tmp_dir=worker_tmp,
                batch_size=batch_size,
                workers=workers,
                shrink_n0=DEFAULT_SHRINK_N0,
                seed=0,
            )

            # Build all 35 banks using cached float64 Cholesky R_up
            dim = int(fit_bundle["local"][(0, 1, True)]["D"])
            hess_cache = HessianCholeskyCache(dim, device)
            banks: dict[str, dict[str, Any]] = {}
            metas: dict[str, dict[str, Any]] = {}
            for spec in arms:
                bk, mt = build_local_bank(fit_bundle, spec, hess_cache, device)
                banks[spec["arm"]] = bk
                metas[spec["arm"]] = mt
            fit_times = fit_bundle["fit_times_s"]
            del fit_bundle, hess_cache
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # --- Phase B: Streaming test evaluation (chunk_size=64 for Colab Free RAM safety) ---
            labels_np = split.labels
            masks_np = split.masks
            test_paths = split.test_paths
            del split
            gc.collect()

            evs = score_realiad_local_streaming(
                test_paths, labels_np, masks_np, encoder, banks, device,
                batch_size=batch_size, workers=workers, chunk_size=chunk_size,
            )
            del masks_np, labels_np, banks
            gc.collect()

            rows = [
                _make_realiad_row(cat, sp, metas[sp["arm"]], evs[sp["arm"]], shared_mib, n_train, n_test)
                for sp in arms
            ]
            elapsed_s = perf_counter() - t_cat
            atomic_write_json(ckpt, {
                "category": cat,
                "shard": shard_of_category(cat),
                "shared_mib": round(shared_mib, 3),
                "elapsed_s": round(elapsed_s, 2),
                "fit_times_s": fit_times,
                "host_env": {"python": platform.python_version(), "torch": torch.__version__, "is_kaggle": IS_KAGGLE},
                "rows": rows,
            })

            rm = {r["arm"]: r for r in rows}
            print(
                f"{tag}   done {cat} ({elapsed_s/60:.1f}m) | "
                f"Glob64={rm['glob_2s_gptq4_64k']['aupro_05_pct']:.2f} "
                f"Hyb64(K16,4b)={rm['hyb_k16_b4_gptq_64k']['aupro_05_pct']:.2f} "
                f"Hyb64(K16,2b)={rm['hyb_k16_b2_gptq_64k']['aupro_05_pct']:.2f} "
                f"RTN4={rm['hyb_k16_b4_rtn_64k']['aupro_05_pct']:.2f} "
                f"Hyb256(K32,4b)={rm['hyb_k32_b4_gptq_256k']['aupro_05_pct']:.2f} "
                f"I-AUC={rm['hyb_k32_b4_gptq_256k']['image_auroc_pct']:.2f}",
                flush=True,
            )
        finally:
            if should_cleanup:
                cleanup_realiad_category(worker_tmp, cat)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    del encoder
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def export_shard_bundle(out_dir: Path, out_zip: Path, cfg: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    ckpt_dir = out_dir / "checkpoints"
    cats_done = []
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            cats_done.append(data.get("category", p.stem))
            rows.extend(data.get("rows", []))

    csv_path = out_dir / "shard_per_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REALIAD_CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in REALIAD_CSV_COLS})

    atomic_write_json(out_dir / "shard_manifest.json", {
        "n_categories": len(cats_done),
        "categories": sorted(cats_done),
        "n_rows": len(rows),
        "stage2_config": cfg,
    })

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in sorted(out_dir.rglob("*")):
            if fpath.is_file():
                zf.write(fpath, fpath.relative_to(out_dir).as_posix())


# ==============================================================================
# Synthetic Self-Test (CPU/GPU, Verifies ALL 35 Real-IAD Arms + Streaming Hist)
# ==============================================================================
def run_realiad_self_test(repo_dir_override: Path | None, out_dir: Path, out_zip: Path) -> int:
    t0 = perf_counter()
    ensure_deps_and_repo(repo_dir_override, install_deps=False)
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    print(f"[SELF-TEST] Running Real-IAD core + 35-arm synthetic test on {dev} ...", flush=True)
    run_core_unit_tests(dev)

    # Verify shard partition covers all 30 unique Real-IAD classes
    assert len(ALL_REALIAD_CLASSES) == 30 and len(set(ALL_REALIAD_CLASSES)) == 30

    arms = make_realiad_arms(DEFAULT_STAGE2_CONFIG)
    d = 768
    n_train, n_test = 12, 10
    p0, p1 = 16, 64
    torch.manual_seed(99)
    centers = torch.randn((4, d)) * 1.5
    basis = torch.linalg.qr(torch.randn((d, 64)), mode="reduced")[0]

    def _gen(n_img: int, p_cnt: int, defect: bool = False) -> torch.Tensor:
        out = torch.empty((n_img, p_cnt, d), dtype=torch.float16)
        for i in range(n_img):
            cid = torch.randint(0, 4, (p_cnt,))
            z = centers[cid] + (torch.randn((p_cnt, 64)) @ basis.T) * 0.4 + torch.randn((p_cnt, d)) * 0.05
            if defect and i >= n_img // 2:
                z[0 : max(2, p_cnt // 8)] += torch.randn((max(2, p_cnt // 8), d)) * 1.2
            out[i] = z.half()
        return out

    train_toks = [_gen(n_train, p0), _gen(n_train, p1)]
    test_toks = [_gen(n_test, p0, True), _gen(n_test, p1, True)]
    labels = np.array([0] * (n_test // 2) + [1] * (n_test - n_test // 2), dtype=np.int64)
    masks = np.zeros((n_test, 256, 256), dtype=np.uint8)
    masks[n_test // 2 :, 20:50, 20:50] = 1

    k0_req, k1_req = required_ks_for_realiad_arms(arms)
    tmp_t = out_dir / "_selftest_tmp"
    fit_bundle = fit_multiscale_local_models(
        [], None, dev,  # type: ignore[arg-type]
        k_values_per_scale=(k0_req, k1_req),
        tmp_dir=tmp_t,
        min_cluster_size=2,
        n_kmeans=2000,
        seed=0,
        preextracted_train_tokens=train_toks,
    )
    assert not list(tmp_t.glob("*.f16")), "Memmap cleanup failed!"

    hc = HessianCholeskyCache(d, dev)
    banks, metas = {}, {}
    for sp in arms:
        bk, mt = build_local_bank(fit_bundle, sp, hc, dev)
        banks[sp["arm"]] = bk
        metas[sp["arm"]] = mt
        if sp["solver"] not in ("fp32_oracle", "uncomp_fp32"):
            assert mt["raw_bytes"] <= int(round(sp["budget_kib"] * 1024)), f"Overflow: {sp['arm']}"
            assert mt["prop1_bound_holds"] == 1, f"Prop1 failed: {sp['arm']}"

    evs = score_realiad_local_streaming(
        [], labels, masks, None, banks, dev, chunk_size=4, preextracted_test_tokens=test_toks
    )
    rows = [_make_realiad_row("audiojack", sp, metas[sp["arm"]], evs[sp["arm"]], 124.6, n_train, n_test) for sp in arms]
    atomic_write_json(out_dir / "checkpoints" / "audiojack.json", {"category": "audiojack", "shard": 6, "rows": rows})
    export_shard_bundle(out_dir, out_zip, DEFAULT_STAGE2_CONFIG)
    print(f"[SELF-TEST] PASS! {len(rows)}/{len(arms)} Real-IAD arms verified in {perf_counter() - t0:.1f}s -> {out_zip}", flush=True)
    return 0


# ==============================================================================


# ==============================================================================
# PART 4: Stage 3 — Real-IAD Shard Merger & Statistical Evaluator
# ==============================================================================
MULTIPART_CLASSES = ("switch", "audiojack", "pcb", "regulator", "transistor1", "usb", "terminalblock")
SMOOTH_COLLAPSE_CLASSES = ("porcelain_doll", "phone_battery", "plastic_plug", "rolled_strip_base", "toothbrush", "fire_hood")


def collect_checkpoints(inputs: list[Path]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Load per-class checkpoint JSONs from folders or zip archives; detect duplicates."""
    by_cat: dict[str, dict[str, Any]] = {}
    notes: list[str] = []

    def _ingest(cat_key: str, payload: dict[str, Any], src: str) -> None:
        cat = str(payload.get("category", cat_key))
        if cat not in ALL_REALIAD_CLASSES:
            return
        if cat in by_cat:
            # Verify cross-host parity if same class was run twice intentionally!
            old_map = {r["arm"]: float(r["aupro_05_pct"]) for r in by_cat[cat]["rows"]}
            new_map = {r["arm"]: float(r["aupro_05_pct"]) for r in payload["rows"]}
            common = sorted(set(old_map) & set(new_map))
            max_diff = max((abs(old_map[a] - new_map[a]) for a in common), default=0.0)
            notes.append(f"Duplicate class '{cat}' from {src}: max cross-host AUPRO@5 diff = {max_diff:.4f} pp")
            return
        by_cat[cat] = payload

    for inp in inputs:
        if inp.is_file() and inp.suffix.lower() == ".zip":
            with zipfile.ZipFile(inp, "r") as zf:
                for name in zf.namelist():
                    if name.endswith(".json") and "/checkpoints/" in f"/{name}":
                        payload = json.loads(zf.read(name).decode("utf-8"))
                        _ingest(Path(name).stem, payload, f"{inp.name}:{name}")
        elif inp.is_dir():
            for p in sorted(inp.rglob("*.json")):
                if p.parent.name == "checkpoints":
                    payload = json.loads(p.read_text(encoding="utf-8"))
                    _ingest(p.stem, payload, str(p))
        else:
            raise FileNotFoundError(f"Input not found: {inp}")

    return by_cat, notes


def load_localsubspace_baseline(sota_csv: Path | None) -> dict[str, dict[str, float]]:
    """Optionally load seed-0 LocalSubspaceAD-B (76.5 MiB) per-class Real-IAD metrics."""
    if sota_csv is None or not sota_csv.is_file():
        return {}
    out: dict[str, dict[str, float]] = {}
    with sota_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("dataset") == "realiad" and r.get("method_id") == "local_subspace_b" and int(r.get("seed", -1)) == 0:
                out[r["category"]] = {
                    "aupro_05_pct": float(r["aupro_05_pct"]),
                    "pixel_ap_pct": float(r["pixel_ap_pct"]),
                    "image_auroc_pct": float(r["image_auroc_pct"]),
                    "kib": float(r["class_bytes"]) / 1024.0,
                }
    return out


def merge_and_analyze(
    inputs: list[Path],
    out_dir: Path,
    *,
    sota_csv: Path | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_cat, notes = collect_checkpoints(inputs)
    present = sorted(by_cat.keys())
    missing = [c for c in ALL_REALIAD_CLASSES if c not in by_cat]
    if missing and not allow_partial:
        raise RuntimeError(f"Missing {len(missing)} Real-IAD classes: {missing}. Pass --allow-partial to inspect anyway.")

    rows: list[dict[str, Any]] = []
    for c in present:
        rows.extend(by_cat[c]["rows"])

    # Preserve arm ordering from first checkpoint
    arm_order: list[str] = []
    for r in rows:
        if r["arm"] not in arm_order:
            arm_order.append(r["arm"])

    # Export merged per_class.csv
    csv_path = out_dir / "per_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REALIAD_CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({col: r.get(col, "") for col in REALIAD_CSV_COLS})

    def _macro(arm: str, subset: tuple[str, ...] | None = None) -> dict[str, float]:
        sub = [r for r in rows if r["arm"] == arm and (subset is None or r["cls"] in subset)]
        if not sub:
            return {}
        return {
            "n_classes": len(sub),
            "kib": round(float(np.mean([float(r["kib"]) for r in sub])), 2),
            "aupro_05_pct": round(float(np.mean([float(r["aupro_05_pct"]) for r in sub])), 3),
            "aupro_30_pct": round(float(np.mean([float(r["aupro_30_pct"]) for r in sub])), 3),
            "pixel_ap_pct": round(float(np.mean([float(r["pixel_ap_pct"]) for r in sub])), 3),
            "image_auroc_pct": round(float(np.mean([float(r["image_auroc_pct"]) for r in sub])), 3),
            "build_energy_ratio": round(float(np.mean([float(r["build_energy_ratio"]) for r in sub])), 3),
            "prop1_pass_frac": round(float(np.mean([float(r["prop1_bound_pass_frac"]) for r in sub])), 4),
            "encode_ms": round(float(np.mean([float(r["encode_ms"]) for r in sub])), 2),
            "load_ms": round(float(np.mean([float(r["load_ms"]) for r in sub])), 2),
        }

    arm_stats = {a: _macro(a) for a in arm_order}
    multipart_stats = {a: _macro(a, MULTIPART_CLASSES) for a in arm_order}
    smooth_stats = {a: _macro(a, SMOOTH_COLLAPSE_CLASSES) for a in arm_order}

    # Parity check against locked Real-IAD numbers
    parity = {}
    if len(present) == 30:
        for k_arm, exp in EXPECTED_REALIAD_PARITY.items():
            if k_arm in arm_stats:
                obs = arm_stats[k_arm]
                parity[k_arm] = {
                    m: {"observed": obs[m], "expected": v, "delta_pp": round(obs[m] - v, 3)}
                    for m, v in exp.items()
                }

    def _pdiff(a1: str, a2: str, metric: str = "aupro_05_pct") -> np.ndarray | None:
        m1 = {r["cls"]: float(r[metric]) for r in rows if r["arm"] == a1}
        m2 = {r["cls"]: float(r[metric]) for r in rows if r["arm"] == a2}
        ks = sorted(set(m1) & set(m2))
        if len(ks) < 2:
            return None
        return np.array([m1[k] - m2[k] for k in ks], dtype=np.float64)

    ls_base = load_localsubspace_baseline(sota_csv)

    def _pdiff_vs_ls(a1: str, metric: str = "aupro_05_pct") -> np.ndarray | None:
        m1 = {r["cls"]: float(r[metric]) for r in rows if r["arm"] == a1}
        ks = sorted(set(m1) & set(ls_base))
        if len(ks) < 2:
            return None
        return np.array([m1[k] - ls_base[k][metric] for k in ks], dtype=np.float64)

    families: dict[str, dict[str, Any]] = {}
    fam_specs = {
        "local_gptq_vs_rtn_and_oracle": [
            ("hyb_16k_b2_gptq_vs_rtn", "hyb_k4_b2_gptq_16k",  "hyb_k4_b2_rtn_16k",   "aupro_05_pct"),
            ("hyb_64k_b4_gptq_vs_rtn", "hyb_k16_b4_gptq_64k", "hyb_k16_b4_rtn_64k",  "aupro_05_pct"),
            ("hyb_64k_b2_gptq_vs_rtn", "hyb_k16_b2_gptq_64k", "hyb_k16_b2_rtn_64k",  "aupro_05_pct"),
            ("hyb_64k_b4_gptq_vs_ora", "hyb_k16_b4_gptq_64k", "hyb_k16_oracle_64k",  "aupro_05_pct"),
        ],
        "local_vs_global_aupro5": [
            ("hyb16k_b2_vs_glob16k",    "hyb_k4_b2_gptq_16k",   "glob_2s_gptq4_16k",  "aupro_05_pct"),
            ("hyb64k_k8b4_vs_glob64k",  "hyb_k8_b4_gptq_64k",   "glob_2s_gptq4_64k",  "aupro_05_pct"),
            ("hyb64k_k16b2_vs_glob64k", "hyb_k16_b2_gptq_64k",  "glob_2s_gptq4_64k",  "aupro_05_pct"),
            ("hyb256k_k32_vs_glob256k", "hyb_k32_b4_gptq_256k", "glob_2s_gptq4_256k", "aupro_05_pct"),
            ("hyb256k_k64_vs_glob256k", "hyb_k64_b4_gptq_256k", "glob_2s_gptq4_256k", "aupro_05_pct"),
            ("asym256k_vs_glob256k",    "asym_k4_32_b4_gptq_256k", "glob_2s_gptq4_256k", "aupro_05_pct"),
            ("hyb64k_k8b2_vs_glob64k",  "hyb_k8_b2_gptq_64k",   "glob_2s_gptq4_64k",  "aupro_05_pct"),
            ("hyb256k_k32b2_vs_glob256k", "hyb_k32_b2_gptq_256k", "glob_2s_gptq4_256k", "aupro_05_pct"),
            ("hyb256k_k32b2_vs_glob64k",  "hyb_k32_b2_gptq_256k", "glob_2s_gptq4_64k",  "aupro_05_pct"),
        ],
        "local_vs_global_iauroc": [
            ("hyb64k_k16b4_iauc_vs_glob64k",   "hyb_k16_b4_gptq_64k",  "glob_2s_gptq4_64k",  "image_auroc_pct"),
            ("hyb256k_k32b4_iauc_vs_glob256k", "hyb_k32_b4_gptq_256k", "glob_2s_gptq4_256k", "image_auroc_pct"),
            ("hyb256k_k32b2_iauc_vs_glob256k", "hyb_k32_b2_gptq_256k", "glob_2s_gptq4_256k", "image_auroc_pct"),
            ("hyb256k_k32b2_iauc_vs_glob64k",  "hyb_k32_b2_gptq_256k", "glob_2s_gptq4_64k",  "image_auroc_pct"),
            ("s784_256k_iauc_vs_glob256k",     "s784_k64_b4_gptq_256k","glob_2s_gptq4_256k", "image_auroc_pct"),
        ],
    }
    for fam, pairs in fam_specs.items():
        diffs = {}
        for cname, a1, a2, met in pairs:
            d = _pdiff(a1, a2, met)
            if d is not None:
                diffs[cname] = d
        if diffs:
            families[fam] = paired_stats_family(diffs)

    if ls_base:
        ls_diffs = {}
        for arm in ("hyb_k16_b4_gptq_64k", "hyb_k16_b2_gptq_64k", "hyb_k32_b4_gptq_256k", "s784_k16_b4_gptq_64k", "s784_k64_b4_gptq_256k"):
            d = _pdiff_vs_ls(arm, "aupro_05_pct")
            if d is not None:
                ls_diffs[f"{arm}_vs_LocalSubspaceAD_B"] = d
        if ls_diffs:
            families["compressed_local_vs_uncompressed_LocalSubspaceAD_B"] = paired_stats_family(ls_diffs)

    summary = {
        "n_categories": len(present),
        "missing_categories": missing,
        "notes": notes,
        "parity": parity,
        "arms": arm_stats,
        "multipart_subgroup": multipart_stats,
        "smooth_subgroup": smooth_stats,
        "contrasts": families,
    }
    atomic_write_json(out_dir / "summary.json", summary)

    # Markdown + LaTeX report
    md = [
        "# Local-Subspace LASQ-AD — Merged Real-IAD Summary",
        f"- Categories merged: **{len(present)}/30** (missing: {missing or 'none'})",
        f"- Notes: {notes or 'none'}",
        "",
        "## All Arms (Real-IAD Macro, Multi-Part vs Smooth Subgroups)",
        "| Arm | KiB | AUPRO@5 | AUPRO@30 | Pix.AP | I-AUC | MultiPart A5 | Smooth A5 | Ratio | Prop1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in arm_order:
        st = arm_stats[a]
        mp = multipart_stats[a].get("aupro_05_pct", 0.0)
        sm = smooth_stats[a].get("aupro_05_pct", 0.0)
        md.append(
            f"| `{a}` | {st['kib']:.1f} | **{st['aupro_05_pct']:.2f}** | {st['aupro_30_pct']:.2f} | "
            f"{st['pixel_ap_pct']:.2f} | {st['image_auroc_pct']:.2f} | {mp:.2f} | {sm:.2f} | "
            f"{st['build_energy_ratio']:.2f}x | {st['prop1_pass_frac']*100:.0f}% |"
        )

    md += ["", "## Paired Contrasts (Wilcoxon + Holm, ±0.50 pp)"]
    for fam, res in families.items():
        md.append(f"\n### {fam}")
        md.append("| Contrast | Delta (pp) | 95% CI | Won | p_holm | Verdict |")
        md.append("| :--- | ---: | :--- | ---: | ---: | :--- |")
        for cname, st in res.items():
            md.append(
                f"| `{cname}` | {st['delta_pp']:+.2f} | [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] | "
                f"{st['won']}/{st['total']} | {st['p_holm']:.4f} | **{st['verdict'].upper()}** |"
            )

    atomic_write_text(out_dir / "summary.md", "\n".join(md) + "\n")
    return summary


def run_merge_self_test() -> int:
    rng = np.random.default_rng(42)
    arms = make_realiad_arms(DEFAULT_STAGE2_CONFIG)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        zips = []
        for s_id in range(1, 7):
            zpath = root / f"shard{s_id}.zip"
            cats = ALL_REALIAD_CLASSES[(s_id - 1) * 5 : s_id * 5]
            with zipfile.ZipFile(zpath, "w") as zf:
                for c in cats:
                    rows = []
                    for a in arms:
                        base_a5 = 89.15 if a["arm"] == "glob_2s_gptq4_64k" else (81.90 if a["arm"] == "glob_2s_gptq4_16k" else 88.0 + float(rng.normal(0, 1.5)))
                        rows.append({
                            "cls": c, "shard": s_id, "arm": a["arm"], "group": a["group"], "arch": a["arch"],
                            "scales": "+".join(str(x) for x in a["scales"]), "ks": "+".join(str(x) for x in a["ks"]),
                            "bits": a["bits"], "solver": a["solver"], "budget_kib": a["budget_kib"],
                            "routing": a["routing"], "fusion_mode": a["fusion_mode"], "scale_weights": "0.40/0.60",
                            "mean_mode": a["mean_mode"], "shrink": 1, "cal_mode": "none",
                            "raw_bytes": int(a["budget_kib"] * 1024), "kib": a["budget_kib"], "shared_mib": 124.6,
                            "cols_scale0": 16, "cols_scale1": 16, "k_eff_scale0": 1, "k_eff_scale1": 16,
                            "aupro_05_pct": round(base_a5, 3), "aupro_30_pct": 97.0, "small_aupro_05_pct": 85.0,
                            "pixel_ap_pct": 40.14, "pixel_auroc_pct": 99.0, "image_auroc_pct": 87.56,
                            "obj_h_gamma": 0.05, "obj_h_raw": 0.04, "build_energy_ratio": 1.15,
                            "delta_spec_norm": 0.3, "sigma_min_uhat": 0.9, "orthonorm_fro_err": 1e-6,
                            "prop1_delta_lt_1_frac": 1.0, "prop1_bound_pass_frac": 1.0, "prop1_bound_holds": 1,
                            "max_map_val": 120.0, "encode_ms": 150.0, "load_ms": 5.0,
                            "n_train": 1200, "n_test": 3800, "n_anom_without_mask": 0,
                        })
                    zf.writestr(f"checkpoints/{c}.json", json.dumps({"category": c, "shard": s_id, "rows": rows}))
            zips.append(zpath)

        out_dir = root / "merged"
        summary = merge_and_analyze(zips, out_dir)
        assert summary["n_categories"] == 30
        assert not summary["missing_categories"]
        assert (out_dir / "per_class.csv").is_file()
        assert (out_dir / "summary.md").is_file()
        assert abs(summary["parity"]["glob_2s_gptq4_64k"]["aupro_05_pct"]["delta_pp"]) < 1e-3
    print("[SELF-TEST] merge_local_subspace_realiad PASS (30/30 classes merged, parity + stats verified)!", flush=True)
    return 0

# ==============================================================================
# PART 5: Unified CLI & Entry Point (--stage dev27 | realiad | merge | --self-test)
# ==============================================================================
def run_all_self_tests(repo_dir_override: Path | None, out_dir: Path) -> int:
    t0 = perf_counter()
    dev_dir = out_dir / "selftest_dev27"
    ri_dir = out_dir / "selftest_realiad"
    run_dev27_self_test(repo_dir_override, dev_dir, out_dir / "selftest_dev27.zip")
    run_realiad_self_test(repo_dir_override, ri_dir, out_dir / "selftest_realiad.zip")
    run_merge_self_test()
    print(f"[UNIFIED SELF-TEST] ALL PASS (core + 87 Dev-27 arms + 35 Real-IAD arms + 30-class merge) in {perf_counter() - t0:.1f}s!", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified Local-Subspace LASQ-AD Runner (Dev-27, Real-IAD, Merge)")
    p.add_argument("--stage", type=str, default="dev27", choices=["dev27", "realiad", "merge"],
                   help="Execution stage: dev27 (Stage 1), realiad (Stage 2), or merge (Stage 3)")
    p.add_argument("inputs", nargs="*", help="Stage=merge: shard zip files and/or checkpoint directories")
    p.add_argument("--repo-dir", type=str, default="", help="Optional local lasq-ad path")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--out-zip", type=str, default=str(DEFAULT_OUT_ZIP))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=64, help="Stage=realiad: streaming chunk size (64 keeps RAM < 5.5 GiB)")
    p.add_argument("--shard", type=int, default=0, choices=[0, 1, 2, 3, 4, 5, 6],
                   help="Stage=realiad: run one of the 6 balanced 5-class shards")
    p.add_argument("--categories", type=str, default="", help="Stage=realiad: comma-separated Real-IAD classes")
    p.add_argument("--all", action="store_true", help="Stage=realiad: run all 30 Real-IAD classes")
    p.add_argument("--config-json", type=str, default="", help="Stage=realiad: optional Stage 2 hyperparameter JSON")
    p.add_argument("--hf-token", type=str, default="", help="Stage=realiad: optional HuggingFace token")
    p.add_argument("--sota-csv", type=str, default="", help="Stage=merge: optional path to sota_lowmem_per_class.csv")
    p.add_argument("--allow-partial", action="store_true", help="Stage=merge: allow merging fewer than 30 classes")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Run synthetic D=768 CPU/GPU verification of all stages")
    p.add_argument("--smoke-test", action="store_true", help="Alias for --self-test (synthetic CPU verification)")
    p.add_argument("--_worker-gpu", type=int, default=-999, help=argparse.SUPPRESS)
    p.add_argument("--_worker-tasks", type=str, default="", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _run_dev27_stage(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_zip = Path(args.out_zip)
    repo_override = Path(args.repo_dir) if args.repo_dir else None

    t_wall = perf_counter()
    ensure_deps_and_repo(repo_override, install_deps=(repo_override is None and not (Path(__file__).resolve().parents[1] / "lasq_ad").is_dir()))

    from experiments.datasets.mvtec_visa import (
        EXPECTED_OFFICIAL_TRAIN_TOTALS,
        MVTEC_CATEGORIES,
        VISA_CATEGORIES,
        count_train_images,
        find_mvtec_root,
        find_visa_root,
    )
    from lasq_ad.features import load_dinov2_encoder

    if args._worker_gpu != -999:
        tasks = [tuple(x.split(":", 1)) for x in args._worker_tasks.split(",") if x]
        datasets = sorted(set(ds for ds, _ in tasks))
        roots = ensure_datasets(find_mvtec_root, find_visa_root, datasets)
        run_dev27_worker(
            tasks, args._worker_gpu, out_dir=out_dir, roots=roots,
            batch_size=args.batch_size, workers=args.workers,
            no_resume=args.no_resume, arms=DEV27_ARMS,
        )
        return 0

    all_tasks = [("mvtec_ad", c) for c in MVTEC_CATEGORIES] + [("visa", c) for c in VISA_CATEGORIES]
    datasets_needed = sorted(set(ds for ds, _ in all_tasks))
    roots = ensure_datasets(find_mvtec_root, find_visa_root, datasets_needed)
    for ds in datasets_needed:
        tot = sum(count_train_images(ds, roots[ds]).values())
        exp = EXPECTED_OFFICIAL_TRAIN_TOTALS[ds]
        if tot != exp:
            raise RuntimeError(f"Train count mismatch for {ds}: {tot} != {exp}")

    enc_tmp = load_dinov2_encoder(arch="b14", device=torch.device("cpu"), max_block=8)
    del enc_tmp
    gc.collect()

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"Starting Dev-27 Local-Subspace sweep: {len(all_tasks)} classes, {len(DEV27_ARMS)} arms, n_gpus={n_gpus}", flush=True)

    if n_gpus >= 2 and len(all_tasks) >= 2:
        t0_tasks, t1_tasks = split_dev27_balanced_2gpus(all_tasks)
        procs = []
        for gid, gtasks in ((0, t0_tasks), (1, t1_tasks)):
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--stage", "dev27",
                "--out-dir", str(out_dir), "--out-zip", str(out_zip),
                "--batch-size", str(args.batch_size), "--workers", str(args.workers),
                "--_worker-gpu", str(gid),
                "--_worker-tasks", ",".join(f"{ds}:{c}" for ds, c in gtasks),
            ]
            if args.repo_dir:
                cmd += ["--repo-dir", args.repo_dir]
            if args.no_resume:
                cmd += ["--no-resume"]
            procs.append(subprocess.Popen(cmd))
        rc = [p.wait() for p in procs]
        if any(r != 0 for r in rc):
            raise RuntimeError(f"Worker subprocesses failed with exit codes: {rc}")
    else:
        run_dev27_worker(
            all_tasks, 0 if n_gpus >= 1 else -1, out_dir=out_dir, roots=roots,
            batch_size=args.batch_size, workers=args.workers,
            no_resume=args.no_resume, arms=DEV27_ARMS,
        )

    summary = build_outputs_dev27(out_dir, out_zip, DEV27_ARMS, perf_counter() - t_wall)
    print(f"\nDONE Dev-27 in {summary['wall_min']} min -> {out_zip}", flush=True)
    return 0


def _run_realiad_stage(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_zip = Path(args.out_zip)
    repo_override = Path(args.repo_dir) if args.repo_dir else None

    cfg = dict(DEFAULT_STAGE2_CONFIG)
    if args.config_json:
        cfg.update(json.loads(Path(args.config_json).read_text(encoding="utf-8")))
    arms = make_realiad_arms(cfg)

    if args.categories.strip():
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    elif args.shard in REALIAD_SHARDS:
        cats = list(REALIAD_SHARDS[args.shard])
    elif args.all:
        cats = list(ALL_REALIAD_CLASSES)
    else:
        raise SystemExit("Stage=realiad requires --shard 1..6, --categories ..., or --all.")

    ensure_deps_and_repo(repo_override, install_deps=(repo_override is None and not (Path(__file__).resolve().parents[1] / "lasq_ad").is_dir()))
    from lasq_ad.features import load_dinov2_encoder

    if args._worker_gpu != -999:
        run_realiad_worker(
            cats, args._worker_gpu, out_dir=out_dir, arms=arms,
            batch_size=args.batch_size, workers=args.workers,
            chunk_size=args.chunk_size, no_resume=args.no_resume,
            hf_token_override=args.hf_token,
        )
        return 0

    t_wall = perf_counter()
    from experiments.datasets.realiad import ensure_realiad_jsons
    ensure_realiad_jsons(REALIAD_WORK_TMP / "shared_jsons", local_root=find_realiad_local(), hf_token=get_hf_token(args.hf_token))
    enc_tmp = load_dinov2_encoder(arch="b14", device=torch.device("cpu"), max_block=8)
    del enc_tmp
    gc.collect()

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"Real-IAD Local-Subspace: {len(cats)} classes ({cats}) | {len(arms)} arms | n_gpus={n_gpus}", flush=True)
    print(f"Active Stage 2 config: {json.dumps(cfg)}", flush=True)

    if n_gpus >= 2 and len(cats) >= 2:
        c0, c1 = cats[0::2], cats[1::2]
        procs = []
        for gid, gcats in ((0, c0), (1, c1)):
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--stage", "realiad",
                "--categories", ",".join(gcats),
                "--out-dir", str(out_dir), "--out-zip", str(out_zip),
                "--batch-size", str(args.batch_size), "--workers", str(args.workers),
                "--chunk-size", str(args.chunk_size),
                "--_worker-gpu", str(gid),
            ]
            if args.config_json:
                cmd += ["--config-json", args.config_json]
            if args.repo_dir:
                cmd += ["--repo-dir", args.repo_dir]
            if args.hf_token:
                cmd += ["--hf-token", args.hf_token]
            if args.no_resume:
                cmd += ["--no-resume"]
            procs.append(subprocess.Popen(cmd))
        rc = [p.wait() for p in procs]
        if any(r != 0 for r in rc):
            raise RuntimeError(f"Worker subprocesses failed: {rc}")
    else:
        run_realiad_worker(
            cats, 0 if n_gpus >= 1 else -1, out_dir=out_dir, arms=arms,
            batch_size=args.batch_size, workers=args.workers,
            chunk_size=args.chunk_size, no_resume=args.no_resume,
            hf_token_override=args.hf_token,
        )

    export_shard_bundle(out_dir, out_zip, cfg)
    print(f"\nDONE Real-IAD shard ({len(cats)} classes) in {(perf_counter() - t_wall)/60:.1f} min -> {out_zip}", flush=True)
    return 0


def _run_merge_stage(args: argparse.Namespace) -> int:
    if not args.inputs:
        raise SystemExit("Stage=merge requires one or more shard zip files / checkpoint directories.")
    sota = Path(args.sota_csv) if args.sota_csv else None
    summary = merge_and_analyze([Path(x) for x in args.inputs], Path(args.out_dir), sota_csv=sota, allow_partial=args.allow_partial)
    print(f"Merged {summary['n_categories']}/30 classes -> {args.out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test or args.smoke_test:
        repo_override = Path(args.repo_dir) if args.repo_dir else None
        return run_all_self_tests(repo_override, Path(args.out_dir))
    if args.stage == "dev27":
        return _run_dev27_stage(args)
    if args.stage == "realiad":
        return _run_realiad_stage(args)
    return _run_merge_stage(args)


if __name__ == "__main__":
    raise SystemExit(main())
