"""
Kaggle GPU T4 script for Tier 4 Systems & Timing Benchmarks (Table 12 parity + Offline Build Cost):

  1. Exact Table 12 (`tab:app-latency`, matching `experiments/benchmark_latency_vram.py`) parity
     benchmark on Tesla T4 (batch size 1, synthetic class matching Dev-27 median spectra:
     D=768, 392+784 px, k_392~580, k_784~550, out_size=(256, 256), blur="gaussian_k3_s4"):
       - LASQ-AD, 64 KiB (with load-time QR: use_qr=True)
       - LASQ-AD, 64 KiB (without load-time QR: use_qr=False)
       - Comp-INT8, 256 KiB (parity anchor vs Table 12: 3.19 ms switch / 1.29 ms scoring)
       - PCA-FP16, uncompressed (parity anchor vs Table 12: 2.89 ms scoring)
       - RP-PCA-Tight-FP16, 64 KiB (NEW row for Table 12: exact S8RP container deserialize +
         `_rp_orthogonal_matrix_f64` PRNG QR regeneration + GPU QR switch time, backbone,
         scoring, total latency, peak GPU MiB, and exact decoded bank VRAM in KiB!)

  2. Offline per-class build time & peak build RAM (Host RSS + GPU VRAM), cleanly split into:
       - Stage A: Streaming DINOv2-B/14 feature extraction + OnlineCovAccumulator (batch=8)
         at N = 200 (MVTec-scale), 600 (VisA-scale), and 1,200 (Real-IAD-scale) images.
       - Stage B: Pure codec encoding (D x D eigendecomposition + DCT + Cholesky + GPTQ4 + pack)
         for LASQ-AD (64 KiB), Comp-LDCT-RTN4 (64 KiB), Comp-INT8 (256 KiB), PCA-FP16,
         and RP-PCA-Tight-FP16 (64 KiB).

Runtime: ~2-4 minutes on a single Kaggle Tesla T4 (zero dataset downloads required!).
Outputs `/kaggle/working/tier4_systems_benchmark.zip` containing:
  - `summary.json` (all medians, IQRs, peak VRAM, Host RSS, decoded VRAM)
  - `summary.md` (Markdown + ready-to-paste LaTeX rows for Table 12 and offline build cost)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
from time import perf_counter
import tracemalloc
from typing import Any
import zipfile

import numpy as np
import torch

try:
    import resource
except ImportError:  # Windows local dry-run
    resource = None  # type: ignore[assignment]

REPO_URLS = (
    "https://github.com/simble2k/lasq-ad.git",
)
REPO_DIR = Path("/tmp/lasq-ad")
IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
OUT_DIR = WORK_ROOT / "tier4_systems_benchmark"
OUT_ZIP = WORK_ROOT / "tier4_systems_benchmark.zip"


def ensure_deps_and_repo(repo_dir_override: Path | None = None, *, install_deps: bool = True) -> Path:
    local_checkout = Path(__file__).resolve().parents[1]
    if repo_dir_override is not None:
        repo_dir = repo_dir_override
    elif (local_checkout / "lasq_ad" / "features.py").is_file():
        repo_dir = local_checkout
    else:
        repo_dir = REPO_DIR
    if install_deps and repo_dir_override is None and repo_dir == REPO_DIR:
        for pkg in ("timm", "huggingface_hub"):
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
        last_err: Exception | None = None
        for url in REPO_URLS:
            try:
                print(f"Cloning {url} -> {repo_dir} ...", flush=True)
                subprocess.run(["git", "clone", "--depth", "1", url, str(repo_dir)], check=True)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if repo_dir.exists():
                    shutil.rmtree(repo_dir)
        if last_err is not None:
            raise RuntimeError(f"Failed to clone repository: {last_err}")

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    return repo_dir


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_rss_mib() -> float:
    """Current process RSS in MiB (Linux /proc/self/status fallback to ru_maxrss)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    if resource is not None:
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    return 0.0


def get_hwm_mib() -> float:
    """Process peak RSS (VmHWM) in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    if resource is not None:
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    return 0.0


def tensor_bytes_recursive(obj: Any, *, cuda_only: bool = True, seen: set[int] | None = None) -> int:
    """Exact tensor byte footprint inside a decoded bank dict."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, torch.Tensor):
        if cuda_only and not obj.is_cuda:
            return 0
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(tensor_bytes_recursive(v, cuda_only=cuda_only, seen=seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes_recursive(v, cuda_only=cuda_only, seen=seen) for v in obj)
    return 0


def summarize_ms(samples: list[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "iqr_ms": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 3),
    }


def make_synthetic_spectra_and_covs(
    device: torch.device,
    d: int = 768,
    target_ranks: tuple[int, int] = (580, 550),
    n_samples: int = 4096,
    seed: int = 42,
):
    """Build synthetic dual-scale DINOv2-B spectra & covariances via official OnlineCovAccumulator
    so types, attributes, and principal ranks (k_392~580, k_784~550) match Dev-27 medians."""
    from experiments.streaming_pca import OnlineCovAccumulator

    rng = np.random.default_rng(seed)
    spectra = []
    mus_f64 = []
    covs_f64 = []
    for k_target in target_ranks:
        g = rng.standard_normal((d, d))
        q, _ = np.linalg.qr(g)
        lo, hi = 0.05, 2.5
        idx = np.arange(1, d + 1, dtype=np.float64)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lam = idx ** (-mid)
            frac = float(np.sum(lam[:k_target]) / np.sum(lam))
            if frac < 0.99:
                lo = mid
            else:
                hi = mid
        std = np.sqrt((idx ** (-0.5 * (lo + hi))) * 12.0)
        mu_true = rng.standard_normal(d) * 0.25
        z = (rng.standard_normal((n_samples, d)) * std[None, :]) @ q.T + mu_true[None, :]
        acc = OnlineCovAccumulator(d, device=device)
        z_t = torch.from_numpy(z.astype(np.float32)).to(device=device, dtype=(torch.float16 if device.type == "cuda" else torch.float32))
        acc.update(z_t.unsqueeze(0))
        sp, cov = acc.finalize(ev_threshold=0.99)
        spectra.append(sp)
        mus_f64.append(sp.mu.detach().cpu().double())
        covs_f64.append(cov.detach().cpu().double())
        del z_t, acc
    return spectra, mus_f64, covs_f64


@torch.no_grad()
def forward_dinov2_multiscale_one(
    x392: torch.Tensor,
    x784: torch.Tensor,
    encoder: torch.nn.Module,
    device: torch.device,
) -> list[torch.Tensor]:
    """Exact match to `experiments/benchmark_latency_vram.py::_forward_dinov2_multiscale_one`."""
    from lasq_ad.features import BLOCKS

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    outs: list[torch.Tensor] = []
    for x in (x392, x784):
        levels = encoder.forward_intermediates(
            x.to(device=device, dtype=dtype),
            indices=list(BLOCKS),
            norm=False,
            stop_early=True,
            output_fmt="NLC",
            intermediates_only=True,
            return_prefix_tokens=True,
        )
        acc = levels[0][0].float()
        for t in levels[1:]:
            acc = acc + t[0].float()
        outs.append(acc / float(len(levels)))
    return outs


def load_rp_pca_bank(payload: bytes, device: torch.device) -> dict[str, Any]:
    """
    Exact deployment-time class switch for `RP-PCA-Tight-FP16` matching `experiments/baselines.py`:
      1. Deserialize S8RP container header + FP16 (basis, mu) arrays.
      2. Regenerate orthonormal random projection P_s via `_rp_orthogonal_matrix_f64` from rp_seed.
      3. Move FP16 basis & mu to device, re-orthonormalize Q_s via reduced QR.
    """
    from experiments.baselines import MAGIC_RP_PCA, _rp_orthogonal_matrix_f64

    t0 = perf_counter()
    if payload[:4] != MAGIC_RP_PCA:
        raise ValueError(f"Bad RP-PCA magic: {payload[:4]!r}")
    hdr_len = struct.unpack("<I", payload[4:8])[0]
    header = json.loads(payload[8 : 8 + hdr_len].decode("utf-8"))
    offset = 8 + hdr_len

    heads: list[dict[str, Any]] = []
    for sm in header["scales"]:
        arr_map: dict[str, np.ndarray] = {}
        for k in sorted(sm["arrays"].keys()):
            meta = sm["arrays"][k]
            nb = int(meta["nbytes"])
            arr = np.frombuffer(payload, dtype=np.dtype(meta["dtype"]), count=nb // np.dtype(meta["dtype"]).itemsize, offset=offset)
            arr_map[k] = arr.reshape(meta["shape"]).copy()
            offset += nb

        dim = int(sm["dim"])
        d_rp = int(sm["d_rp"])
        rp_seed = int(sm["rp_seed"])
        side = str(sm["side"])
        m_cols = int(sm["m"])

        p_mat = _rp_orthogonal_matrix_f64(dim, d_rp, rp_seed, device).float()
        u_hat = torch.as_tensor(arr_map["basis"], device=device, dtype=torch.float32)
        q_mat = torch.linalg.qr(u_hat, mode="reduced")[0] if u_hat.shape[1] > 0 else u_hat
        mu = torch.as_tensor(arr_map["mu"], device=device, dtype=torch.float32)
        heads.append({
            "P": p_mat,
            "mu": mu,
            "Q": q_mat,
            "side": side,
            "dim": dim,
            "d_rp": d_rp,
            "m": m_cols,
        })

    sync(device)
    return {
        "header": header,
        "heads": heads,
        "load_ms": (perf_counter() - t0) * 1000.0,
    }


def benchmark_table12(
    encoder: torch.nn.Module | None,
    spectra: list,
    mus_f64: list[torch.Tensor],
    covs_f64: list[torch.Tensor],
    device: torch.device,
    *,
    n_warmup: int = 15,
    n_iters: int = 60,
    n_switch_reps: int = 25,
) -> dict[str, Any]:
    """Exact Table 12 timing & peak VRAM benchmark (batch size 1, matching benchmark_latency_vram.py)."""
    from lasq_ad.bank import encode_bank, load_bank
    from lasq_ad.scoring import score_multiscale_bank
    from experiments.baselines import encode_and_load_rp_pca_tight, score_rp_pca_bank

    x392 = torch.randn(1, 3, 392, 392)
    x784 = torch.randn(1, 3, 784, 784)
    # Fallback synthetic tokens only used in --mock-encoder CPU dry-run
    mock_toks = [torch.randn(1, 784, 768), torch.randn(1, 3136, 768)]

    def _run_backbone():
        if encoder is None:
            return [t.to(device) for t in mock_toks]
        return forward_dinov2_multiscale_one(x392, x784, encoder, device)

    enc_lasq_qr = encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_f64, use_qr=True, side_mode="minor")
    enc_lasq_noqr = encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_f64, use_qr=False, side_mode="minor")
    enc_int8 = encode_bank(spectra, "Comp-INT8", budget_kib=256.0, covs=covs_f64, use_qr=True, side_mode="minor")
    enc_pca16 = encode_bank(spectra, "PCA-FP16", budget_kib=None, covs=covs_f64, use_qr=True, side_mode="top")
    rp_encoded = encode_and_load_rp_pca_tight(mus_f64, covs_f64, budget_kib=64.0, device=device)

    cuda_only = device.type == "cuda"
    results: dict[str, Any] = {}

    def _bench_standard(name: str, enc_obj: dict):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        sw_samples: list[float] = []
        bank = None
        for r in range(n_switch_reps + 3):
            sync(device)
            t0 = perf_counter()
            bank = load_bank(enc_obj["payload"], device=device, compute_diagnostics=False)
            sync(device)
            dt = (perf_counter() - t0) * 1000.0
            if r >= 3:
                sw_samples.append(dt)
        assert bank is not None

        decoded_vram_kib = round(tensor_bytes_recursive(bank["heads"], cuda_only=cuda_only) / 1024.0, 2)

        for _ in range(n_warmup):
            toks = _run_backbone()
            _ = score_multiscale_bank(toks, bank, device, out_size=(256, 256), blur_mode="gaussian_k3_s4")
            sync(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        bb_samples, sc_samples, tot_samples = [], [], []
        for _ in range(n_iters):
            sync(device)
            t0 = perf_counter()
            toks = _run_backbone()
            sync(device)
            t1 = perf_counter()
            _ = score_multiscale_bank(toks, bank, device, out_size=(256, 256), blur_mode="gaussian_k3_s4")
            sync(device)
            t2 = perf_counter()
            bb_samples.append((t1 - t0) * 1000.0)
            sc_samples.append((t2 - t1) * 1000.0)
            tot_samples.append((t2 - t0) * 1000.0)

        peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2) if device.type == "cuda" else 0.0
        results[name] = {
            "kib": round(enc_obj["raw_bytes"] / 1024.0, 2),
            "cols_per_scale": list(enc_obj["cols_per_scale"]),
            "decoded_bank_vram_kib": decoded_vram_kib,
            "switch": summarize_ms(sw_samples),
            "backbone": summarize_ms(bb_samples),
            "scoring": summarize_ms(sc_samples),
            "total": summarize_ms(tot_samples),
            "peak_gpu_mib": peak_mib,
        }
        del bank
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _bench_standard("lasq_64k_qr", enc_lasq_qr)
    _bench_standard("lasq_64k_no_qr", enc_lasq_noqr)
    _bench_standard("comp_int8_256k", enc_int8)
    _bench_standard("pca_fp16", enc_pca16)

    # Benchmark RP-PCA-Tight-FP16 (64 KiB) with EXACT S8RP load + PRNG QR regeneration
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    sw_rp_samples: list[float] = []
    rp_loaded = None
    for r in range(n_switch_reps + 3):
        rp_loaded = load_rp_pca_bank(rp_encoded["payload"], device=device)
        if r >= 3:
            sw_rp_samples.append(float(rp_loaded["load_ms"]))
    assert rp_loaded is not None

    # Verify numerical parity between load_rp_pca_bank and encode_and_load_rp_pca_tight
    max_p_diff = max(
        float((h1["P"] - h2["P"]).abs().max().item())
        for h1, h2 in zip(rp_loaded["heads"], rp_encoded["heads"], strict=True)
    )
    decoded_rp_vram_kib = round(tensor_bytes_recursive(rp_loaded["heads"], cuda_only=cuda_only) / 1024.0, 2)

    for _ in range(n_warmup):
        toks = _run_backbone()
        _ = score_rp_pca_bank(toks, rp_loaded, device, out_size=(256, 256))
        sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    bb_rp, sc_rp, tot_rp = [], [], []
    for _ in range(n_iters):
        sync(device)
        t0 = perf_counter()
        toks = _run_backbone()
        sync(device)
        t1 = perf_counter()
        _ = score_rp_pca_bank(toks, rp_loaded, device, out_size=(256, 256))
        sync(device)
        t2 = perf_counter()
        bb_rp.append((t1 - t0) * 1000.0)
        sc_rp.append((t2 - t1) * 1000.0)
        tot_rp.append((t2 - t0) * 1000.0)

    peak_rp_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2) if device.type == "cuda" else 0.0
    results["rp_pca_tight_64k"] = {
        "kib": round(rp_encoded["raw_bytes"] / 1024.0, 2),
        "d_rp_per_scale": list(rp_encoded["d_rp_per_scale"]),
        "cols_per_scale": list(rp_encoded["cols_per_scale"]),
        "sides_per_scale": list(rp_encoded["sides_per_scale"]),
        "reload_max_P_diff": max_p_diff,
        "decoded_bank_vram_kib": decoded_rp_vram_kib,
        "switch": summarize_ms(sw_rp_samples),
        "backbone": summarize_ms(bb_rp),
        "scoring": summarize_ms(sc_rp),
        "total": summarize_ms(tot_rp),
        "peak_gpu_mib": peak_rp_mib,
    }
    return results


@torch.no_grad()
def benchmark_offline_build(
    encoder: torch.nn.Module | None,
    spectra: list,
    mus_f64: list[torch.Tensor],
    covs_f64: list[torch.Tensor],
    device: torch.device,
    *,
    batch_size: int = 8,
    n_images_list: tuple[int, ...] = (200, 600, 1200),
    n_codec_repeats: int = 10,
) -> dict[str, Any]:
    """Measure offline build time and peak Host/GPU RAM separated into Extraction vs. Codec."""
    from lasq_ad.bank import encode_bank
    from lasq_ad.features import BLOCKS
    from experiments.baselines import encode_and_load_rp_pca_tight
    from experiments.streaming_pca import OnlineCovAccumulator

    stage_a: dict[str, Any] = {}
    if encoder is not None:
        batch_392_cpu = torch.randn(batch_size, 3, 392, 392, dtype=torch.float16)
        batch_784_cpu = torch.randn(batch_size, 3, 784, 784, dtype=torch.float16)
        # Warmup
        _ = forward_dinov2_multiscale_one(batch_392_cpu[:1], batch_784_cpu[:1], encoder, device)
        sync(device)

        for n_imgs in n_images_list:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            rss_before = get_rss_mib()
            tracemalloc.start()

            acc392 = OnlineCovAccumulator(768, device=device)
            acc784 = OnlineCovAccumulator(768, device=device)
            n_batches = math.ceil(n_imgs / batch_size)
            dtype = torch.float16 if device.type == "cuda" else torch.float32

            sync(device)
            t0 = perf_counter()
            for b in range(n_batches):
                cur_bs = min(batch_size, n_imgs - b * batch_size)
                x392 = batch_392_cpu[:cur_bs].to(device=device, dtype=dtype, non_blocking=True)
                x784 = batch_784_cpu[:cur_bs].to(device=device, dtype=dtype, non_blocking=True)

                lv392 = encoder.forward_intermediates(
                    x392, indices=list(BLOCKS), norm=False, stop_early=True,
                    output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
                )
                tok392 = (sum(t[0].float() for t in lv392) / float(len(BLOCKS))).to(dtype)
                acc392.update(tok392)

                lv784 = encoder.forward_intermediates(
                    x784, indices=list(BLOCKS), norm=False, stop_early=True,
                    output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
                )
                tok784 = (sum(t[0].float() for t in lv784) / float(len(BLOCKS))).to(dtype)
                acc784.update(tok784)

            sp392, cov392 = acc392.finalize(ev_threshold=0.99)
            sp784, cov784 = acc784.finalize(ev_threshold=0.99)
            sync(device)
            elapsed_s = perf_counter() - t0

            _, py_peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss_after = get_rss_mib()
            peak_gpu_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2) if device.type == "cuda" else 0.0

            stage_a[f"N_{n_imgs}"] = {
                "n_images": n_imgs,
                "elapsed_s": round(elapsed_s, 3),
                "ms_per_image": round(elapsed_s * 1000.0 / n_imgs, 2),
                "py_peak_mib": round(py_peak_b / (1024.0 ** 2), 2),
                "rss_before_mib": round(rss_before, 2),
                "rss_after_mib": round(rss_after, 2),
                "peak_gpu_mib": peak_gpu_mib,
            }
            del acc392, acc784, sp392, sp784, cov392, cov784

    # --- Stage B: Pure Offline Codec Encoding (PCA eigendecomp + codec pack) ---
    stage_b: dict[str, Any] = {}

    def _eigendecomp_2scales():
        out = []
        for cov in covs_f64:
            c = 0.5 * (cov + cov.T)
            evals, evecs = torch.linalg.eigh(c)
            out.append((evals.flip(0), evecs.flip(1)))
        return out

    def _bench_stage(name: str, fn):
        _ = fn()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tracemalloc.start()
        samples = []
        for _ in range(n_codec_repeats):
            sync(device)
            t0 = perf_counter()
            _ = fn()
            sync(device)
            samples.append((perf_counter() - t0) * 1000.0)
        _, py_peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_gpu_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2) if device.type == "cuda" else 0.0
        stage_b[name] = {
            **summarize_ms(samples),
            "py_peak_mib": round(py_peak_b / (1024.0 ** 2), 2),
            "peak_gpu_mib": peak_gpu_mib,
        }

    _bench_stage("eigendecomp_2scales_cpu_f64", _eigendecomp_2scales)
    _bench_stage("encode_lasq_gptq4_64k_only", lambda: encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_f64, side_mode="minor"))
    _bench_stage("encode_ldct_rtn4_64k_only", lambda: encode_bank(spectra, "Comp-LDCT-RTN4", budget_kib=64.0, covs=covs_f64, side_mode="minor"))
    _bench_stage("encode_comp_int8_256k_only", lambda: encode_bank(spectra, "Comp-INT8", budget_kib=256.0, covs=None, side_mode="minor"))
    _bench_stage("encode_pca_fp16_only", lambda: encode_bank(spectra, "PCA-FP16", budget_kib=None, covs=None, side_mode="top"))
    _bench_stage(
        "full_codec_lasq_gptq4_64k",
        lambda: (_eigendecomp_2scales(), encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_f64, side_mode="minor")),
    )
    _bench_stage(
        "full_codec_rp_pca_tight_64k",
        lambda: encode_and_load_rp_pca_tight(mus_f64, covs_f64, budget_kib=64.0, device=device),
    )

    return {
        "stage_a_streaming_extraction": stage_a,
        "stage_b_codec_encoding": stage_b,
        "process_hwm_mib": round(get_hwm_mib(), 2),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-warmup", type=int, default=15)
    ap.add_argument("--n-iters", type=int, default=60)
    ap.add_argument("--n-switch-reps", type=int, default=25)
    ap.add_argument("--n-codec-repeats", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="Fast smoke test (~30s)")
    ap.add_argument("--repo-dir", type=str, default="", help="Optional local repo path (skip git clone)")
    ap.add_argument("--mock-encoder", action="store_true", help="Skip DINOv2 download (CPU dry-run check)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.quick:
        args.n_warmup = 3
        args.n_iters = 10
        args.n_switch_reps = 5
        args.n_codec_repeats = 3
        n_images_list = (40, 120)
    else:
        n_images_list = (200, 600, 1200)

    ensure_deps_and_repo(Path(args.repo_dir) if args.repo_dir else None, install_deps=not args.mock_encoder)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"Device: {device} | GPU: {gpu_name} | PyTorch: {torch.__version__}", flush=True)

    t_start = perf_counter()
    encoder = None
    if not args.mock_encoder:
        from lasq_ad.features import load_dinov2_encoder
        print("Loading frozen DINOv2-B/14-reg4 (blocks 0..8, FP16) ...", flush=True)
        encoder = load_dinov2_encoder(arch="b14", device=device, max_block=8)

    print("Generating synthetic dual-scale spectra (k_392~580, k_784~550) ...", flush=True)
    spectra, mus_f64, covs_f64 = make_synthetic_spectra_and_covs(device, d=768, target_ranks=(580, 550), seed=42)
    print(f"  Synthetic k_top: {[int(sp.k_top) for sp in spectra]} | dims: {[int(sp.dim) for sp in spectra]}", flush=True)

    print("Running Part 1: Table 12 inference, switch, and VRAM parity benchmark ...", flush=True)
    t12 = benchmark_table12(
        encoder, spectra, mus_f64, covs_f64, device,
        n_warmup=args.n_warmup, n_iters=args.n_iters, n_switch_reps=args.n_switch_reps,
    )

    print("Running Part 2: Offline build time & peak RAM benchmark ...", flush=True)
    build = benchmark_offline_build(
        encoder, spectra, mus_f64, covs_f64, device,
        batch_size=args.batch_size, n_images_list=n_images_list, n_codec_repeats=args.n_codec_repeats,
    )

    summary = {
        "quick": bool(args.quick),
        "mock_encoder": bool(args.mock_encoder),
        "elapsed_min": round((perf_counter() - t_start) / 60.0, 2),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu": gpu_name,
        },
        "table12_latency_vram": t12,
        "offline_build": build,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Tier 4 Systems Benchmark: Table 12 Parity + RP-PCA-Tight-FP16 + Offline Build Cost",
        "",
        f"- GPU: `{gpu_name}` | PyTorch: `{torch.__version__}` | Elapsed: `{summary['elapsed_min']} min`",
        "",
        "## Part 1: Inference, Class Switch, and GPU Memory (Table 12 parity, batch=1)",
        "| Method | File (KiB) | Decoded Bank (KiB) | Switch p50 (ms) | Backbone p50 (ms) | Scoring p50 (ms) | Total p50 (ms) | Peak GPU (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in t12.items():
        md.append(
            f"| `{k}` | {v['kib']:.1f} | {v['decoded_bank_vram_kib']:.1f} | "
            f"{v['switch']['median_ms']:.2f} | {v['backbone']['median_ms']:.2f} | "
            f"{v['scoring']['median_ms']:.2f} | {v['total']['median_ms']:.2f} | {v['peak_gpu_mib']:.1f} |"
        )

    if build["stage_a_streaming_extraction"]:
        md += [
            "",
            "## Part 2A: Offline Streaming Feature Extraction + Eigendecomp (batch=8, DINOv2-B 392+784 px)",
            "| Class Size ($N$ images) | Wall Time (s) | ms / image | Py Peak RAM (MiB) | Peak GPU (MiB) |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, v in build["stage_a_streaming_extraction"].items():
            md.append(
                f"| {v['n_images']} | {v['elapsed_s']:.2f} | {v['ms_per_image']:.2f} | "
                f"{v['py_peak_mib']:.1f} | {v['peak_gpu_mib']:.1f} |"
            )

    md += [
        "",
        "## Part 2B: Pure Offline Codec Encoding (2 scales, D=768)",
        "| Stage / Codec | Median (ms) | IQR (ms) | Py Peak RAM (MiB) | Peak GPU (MiB) |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in build["stage_b_codec_encoding"].items():
        md.append(
            f"| `{k}` | {v['median_ms']:.2f} | {v['iqr_ms']:.2f} | {v['py_peak_mib']:.1f} | {v['peak_gpu_mib']:.1f} |"
        )

    rp = t12["rp_pca_tight_64k"]
    md += [
        "",
        "## Ready-to-Paste LaTeX Row for Table 12 (`tab:app-latency`)",
        "```latex",
        f"RP-PCA-Tight-FP16, 64\\KiB{{}} (DINOv2-B) & {rp['kib']:.1f} & {rp['switch']['median_ms']:.2f} & "
        f"{rp['backbone']['median_ms']:.2f} & {rp['scoring']['median_ms']:.2f} & "
        f"{rp['total']['median_ms']:.2f} & {rp['peak_gpu_mib']:.1f}\\\\",
        "```",
    ]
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
