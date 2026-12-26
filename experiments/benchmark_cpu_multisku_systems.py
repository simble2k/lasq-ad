"""
Kaggle script for Tier 5 Systems & CPU / 1,000-SKU Benchmarks (zero dataset downloads required!):

  Part A — CPU Inference & Class-Switch Latency (1-thread and 4-thread via `torch.set_num_threads`):
    - Codecs on synthetic dual-scale spectra (D=768, k_392~580, k_784~550):
        * `lasq_64k_qr`        (LASQ-AD 64 KiB, load-time QR enabled)
        * `lasq_64k_no_qr`     (LASQ-AD 64 KiB, load-time QR disabled)
        * `comp_int8_256k`     (Comp-INT8 256 KiB)
        * `pca_fp16`           (PCA-FP16 uncompressed)
        * `rp_pca_tight_64k`   (RP-PCA-Tight-FP16 64 KiB, exact S8RP deserialize + PRNG QR regen)
    - Reports median / p95 / IQR of `switch_ms`, `scoring_ms` (`out_size=(256, 256)`),
      and `decoded_bank_ram_kib`.
    - Also measures DINOv2-B/14 and DINOv2-S/14 CPU forward latency (FP32, blocks 5..8 mean,
      392+784 px) at 1-thread and 4-thread (skipped when `--mock-encoder` is set).

  Part B — 1,000-SKU Catalog Resident Memory & Rapid Switching Benchmark:
    - Instantiates 1,000 distinct serialized payloads in host RAM (100 in `--quick` mode),
      each freshly allocated and perturbed on every 4 KiB page (keeping values finite and
      containers valid) so neither Python nor OS/KSM deduplicates references or pages:
        * `lasq_64k_qr`      (~62.5 MiB for 1,000 SKUs)
        * `comp_int8_256k`   (~249 MiB for 1,000 SKUs)
        * `rp_pca_tight_64k` (~62 MiB for 1,000 SKUs)
        * `pca_fp16`         (~1.53 GiB for 1,000 SKUs; freed immediately after measurement)
    - Reports exact total serialized MiB, actual host RSS delta (MiB), and rapid switching
      wall time + throughput (switches/sec) across 200 distinct classes (20 in `--quick`)
      doing `decode/load + score 1 image` on CPU 4-thread AND on CUDA GPU (if available).

  Part C — Pure Offline Encode Cost (CPU 4-thread, 2 scales, D=768):
    - Compares at BOTH 64 KiB (`m=80`) and 16 KiB (`m=16`):
        * `rtn4_peak`          (peak-scaled INT4 RTN, 1 FP16 scale/col)
        * `rtn4_mse_clip`      (MSE-optimal clipped INT4 RTN, `S1_ALPHAS`, 1 FP16 scale/col)
        * `rtn4_group64`       (group-64 INT4 RTN, noting +22 B/col scale overhead vs 1 scale/col)
        * `gptq4_1pass`        (exact repo 1-pass GPTQ4)
        * `gptq4_cd10`         (GPTQ4 init + 10 sweeps vectorized Coordinate Descent)
        * `rtn4_cd10`          (RTN4-peak init + 10 sweeps vectorized Coordinate Descent)
        * `rp_pca_tight`       (exact `encode_and_load_rp_pca_tight` on CPU at matching budget)
    - Reports `encode_ms`, exact transform-space objective `tr(Delta^T H_gamma Delta)`,
      monotonicity check across all 10 CD sweeps, and post-QR normal-energy ratio
      `tr(Q_hat^T Sigma Q_hat) / tr(U_true^T Sigma U_true)` plus `sin_theta_max`.

Outputs `/kaggle/working/tier5_cpu_multisku_systems.zip` containing `summary.json` and `summary.md`.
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
OUT_DIR = WORK_ROOT / "tier5_cpu_multisku_systems"
OUT_ZIP = WORK_ROOT / "tier5_cpu_multisku_systems.zip"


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
    """Current process RSS in MiB (Linux /proc/self/status, Windows psapi, or ru_maxrss)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024.0 ** 2)
        except Exception:
            pass
    if resource is not None:
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    return 0.0


def tensor_bytes_recursive(obj: Any, *, cuda_only: bool = False, seen: set[int] | None = None) -> int:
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
        z_t = torch.from_numpy(z.astype(np.float32)).to(
            device=device,
            dtype=(torch.float16 if device.type == "cuda" else torch.float32),
        )
        acc.update(z_t.unsqueeze(0))
        sp, cov = acc.finalize(ev_threshold=0.99)
        spectra.append(sp)
        mus_f64.append(sp.mu.detach().cpu().double())
        covs_f64.append(cov.detach().cpu().double())
        del z_t, acc
    return spectra, mus_f64, covs_f64


@torch.no_grad()
def forward_dinov2_multiscale_one_cpu(
    x392: torch.Tensor,
    x784: torch.Tensor,
    encoder: torch.nn.Module,
) -> list[torch.Tensor]:
    """FP32 CPU dual-scale DINOv2 forward (blocks 5..8 mean, 392+784 px)."""
    from lasq_ad.features import BLOCKS

    outs: list[torch.Tensor] = []
    for x in (x392, x784):
        levels = encoder.forward_intermediates(
            x,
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
    """Exact deployment-time class switch for `RP-PCA-Tight-FP16` matching `experiments/baselines.py`."""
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
            arr = np.frombuffer(
                payload,
                dtype=np.dtype(meta["dtype"]),
                count=nb // np.dtype(meta["dtype"]).itemsize,
                offset=offset,
            )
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


def _find_array_regions(payload: bytes) -> list[tuple[str, str, int, int]]:
    """Locate (name, dtype, start_offset, nbytes) of every raw array inside an SC3B or S8RP payload."""
    hdr_len = struct.unpack("<I", payload[4:8])[0]
    header = json.loads(payload[8 : 8 + hdr_len].decode("utf-8"))
    offset = 8 + hdr_len
    regions: list[tuple[str, str, int, int]] = []
    for sm in header["scales"]:
        for name in sorted(sm["arrays"].keys()):
            spec = sm["arrays"][name]
            nb = int(spec["nbytes"])
            regions.append((name, str(spec["dtype"]), offset, nb))
            offset += nb
    return regions


def build_distinct_catalog(base_payload: bytes, n_skus: int) -> list[bytes]:
    """Instantiate `n_skus` freshly allocated, distinct serialized payloads of exact same size.

    To defeat both Python interning and OS/KSM page deduplication while keeping every array
    strictly finite and container-valid, we allocate a new `bytearray` per SKU, slightly
    perturb `mu[0]` in FP16, and flip a harmless LSB byte on every 4 KiB page of `basis`.
    """
    regions = _find_array_regions(base_payload)
    mu_info = next((r for r in regions if r[0] == "mu" and r[3] >= 4), None)
    basis_regions = [r for r in regions if r[0] == "basis" and r[3] > 0]

    # Precompute page offsets inside basis regions where a 1-bit flip is guaranteed safe.
    page_positions: list[tuple[int, str]] = []
    for _, dtype_str, start, nb in basis_regions:
        if dtype_str == "float16":
            # Even byte index in little-endian float16 is low mantissa byte -> flip bit 0 keeps finite.
            for p in range(0, nb, 4096):
                even_p = p if (p % 2 == 0) else p - 1
                if 0 <= even_p < nb:
                    page_positions.append((start + even_p, dtype_str))
        else:
            for p in range(0, nb, 4096):
                page_positions.append((start + p, dtype_str))

    base_mu_val = 0.0
    if mu_info is not None:
        base_mu_val = float(np.frombuffer(base_payload[mu_info[2] : mu_info[2] + 2], dtype=np.float16)[0])

    catalog: list[bytes] = []
    for i in range(n_skus):
        buf = bytearray(base_payload)
        if mu_info is not None:
            # Tiny deterministic finite shift unique across 1,000 SKUs
            delta = (i % 1000) * 1e-3
            new_mu_bytes = np.float16(base_mu_val + delta).tobytes()
            buf[mu_info[2] : mu_info[2] + 2] = new_mu_bytes
            tag_bytes = struct.pack("<H", i & 0xFFFF)
            # Also perturb mu[1] subtly using index-derived float16 offset so header/mu pages differ
            buf[mu_info[2] + 2 : mu_info[2] + 4] = np.float16(
                ((tag_bytes[0] * 13 + tag_bytes[1] * 3) % 256 - 128) * 1e-4
            ).tobytes()
        # Unique perturbation per 4 KiB page inside basis so KSM cannot merge pages across SKUs
        for k, (pos, dtype_str) in enumerate(page_positions):
            if ((i + k) & 1) == 0:
                continue
            b = buf[pos]
            if dtype_str == "float16":
                buf[pos] = b ^ 0x01
            elif dtype_str == "int8":
                # Keep away from -128 (0x80) so values stay in [-127, 127]
                if b not in (0x80, 0x81):
                    buf[pos] = b ^ 0x01
            else:
                # Packed uint8 INT4 nibbles live in [1, 15]; toggle low nibble bit only if >= 2
                lo = b & 0x0F
                if lo >= 2:
                    buf[pos] = b ^ 0x01
                elif lo == 1:
                    buf[pos] = b ^ 0x02
        catalog.append(bytes(buf))
    return catalog


def benchmark_part_a_cpu(
    encoded_banks: dict[str, dict[str, Any]],
    *,
    thread_counts: tuple[int, ...] = (1, 4),
    n_warmup: int = 5,
    n_iters: int = 20,
    n_switch_reps: int = 15,
    mock_encoder: bool = False,
    n_enc_warmup: int = 2,
    n_enc_iters: int = 5,
) -> dict[str, Any]:
    """Part A: CPU inference, class-switch latency, and decoded RAM (1-thread & 4-thread)."""
    from lasq_ad.bank import load_bank
    from lasq_ad.scoring import score_multiscale_bank
    from experiments.baselines import score_rp_pca_bank

    cpu = torch.device("cpu")
    mock_toks = [torch.randn(1, 784, 768), torch.randn(1, 3136, 768)]
    x392 = torch.randn(1, 3, 392, 392, dtype=torch.float32)
    x784 = torch.randn(1, 3, 784, 784, dtype=torch.float32)

    orig_threads = torch.get_num_threads()
    out: dict[str, Any] = {"codecs": {}, "backbones": {}}

    # Measure codecs per thread count
    for nt in thread_counts:
        torch.set_num_threads(nt)
        key = f"threads_{nt}"
        codec_res: dict[str, Any] = {}
        for name, enc_obj in encoded_banks.items():
            is_rp = name == "rp_pca_tight_64k"
            gc.collect()
            sw_samples: list[float] = []
            bank = None
            for r in range(n_switch_reps + 2):
                t0 = perf_counter()
                if is_rp:
                    bank = load_rp_pca_bank(enc_obj["payload"], device=cpu)
                else:
                    bank = load_bank(enc_obj["payload"], device=cpu, compute_diagnostics=False)
                dt = (perf_counter() - t0) * 1000.0
                if r >= 2:
                    sw_samples.append(dt)
            assert bank is not None
            decoded_ram_kib = round(tensor_bytes_recursive(bank["heads"], cuda_only=False) / 1024.0, 2)

            for _ in range(n_warmup):
                if is_rp:
                    _ = score_rp_pca_bank(mock_toks, bank, cpu, out_size=(256, 256))
                else:
                    _ = score_multiscale_bank(mock_toks, bank, cpu, out_size=(256, 256), blur_mode="gaussian_k3_s4")

            sc_samples: list[float] = []
            for _ in range(n_iters):
                t0 = perf_counter()
                if is_rp:
                    _ = score_rp_pca_bank(mock_toks, bank, cpu, out_size=(256, 256))
                else:
                    _ = score_multiscale_bank(mock_toks, bank, cpu, out_size=(256, 256), blur_mode="gaussian_k3_s4")
                sc_samples.append((perf_counter() - t0) * 1000.0)

            codec_res[name] = {
                "file_kib": round(enc_obj["raw_bytes"] / 1024.0, 2),
                "cols_per_scale": list(enc_obj["cols_per_scale"]),
                "decoded_bank_ram_kib": decoded_ram_kib,
                "switch": summarize_ms(sw_samples),
                "scoring": summarize_ms(sc_samples),
            }
            del bank
            gc.collect()
        out["codecs"][key] = codec_res

    # Measure DINOv2-B/14 and DINOv2-S/14 CPU forward latency (FP32)
    if not mock_encoder:
        from lasq_ad.features import load_dinov2_encoder

        for arch, label in (("b14", "dinov2_b14"), ("s14", "dinov2_s14")):
            print(f"  Loading {label} on CPU (FP32, blocks 0..8) ...", flush=True)
            encoder = load_dinov2_encoder(arch=arch, device="cpu", max_block=8).float()
            out["backbones"][label] = {}
            for nt in thread_counts:
                torch.set_num_threads(nt)
                for _ in range(n_enc_warmup):
                    _ = forward_dinov2_multiscale_one_cpu(x392, x784, encoder)
                samples: list[float] = []
                for _ in range(n_enc_iters):
                    t0 = perf_counter()
                    _ = forward_dinov2_multiscale_one_cpu(x392, x784, encoder)
                    samples.append((perf_counter() - t0) * 1000.0)
                out["backbones"][label][f"threads_{nt}"] = summarize_ms(samples)
                print(
                    f"    {label} ({nt}T): p50={out['backbones'][label][f'threads_{nt}']['median_ms']:.1f} ms "
                    f"(p95={out['backbones'][label][f'threads_{nt}']['p95_ms']:.1f} ms)",
                    flush=True,
                )
            del encoder
            gc.collect()

    torch.set_num_threads(orig_threads)
    return out


def benchmark_part_b_multisku(
    encoded_banks: dict[str, dict[str, Any]],
    *,
    n_skus: int = 1000,
    n_switches: int = 200,
    cpu_threads: int = 4,
) -> dict[str, Any]:
    """Part B: 1,000-SKU catalog resident RAM & rapid class-switch throughput (CPU 4T + CUDA if avail)."""
    from lasq_ad.bank import load_bank
    from lasq_ad.scoring import score_multiscale_bank
    from experiments.baselines import score_rp_pca_bank

    codec_order = ("lasq_64k_qr", "comp_int8_256k", "rp_pca_tight_64k", "pca_fp16")
    n_sw = min(n_switches, n_skus)
    cpu_dev = torch.device("cpu")
    cuda_dev = torch.device("cuda:0") if torch.cuda.is_available() else None
    mock_toks_cpu = [torch.randn(1, 784, 768), torch.randn(1, 3136, 768)]
    mock_toks_gpu = [t.to(cuda_dev) for t in mock_toks_cpu] if cuda_dev is not None else None

    orig_threads = torch.get_num_threads()
    results: dict[str, Any] = {
        "n_skus": n_skus,
        "n_switches": n_sw,
        "cuda_available": cuda_dev is not None,
        "catalogs": {},
    }

    for name in codec_order:
        enc_obj = encoded_banks[name]
        is_rp = name == "rp_pca_tight_64k"
        gc.collect()
        rss_before = get_rss_mib()
        t_alloc0 = perf_counter()
        catalog = build_distinct_catalog(enc_obj["payload"], n_skus)
        alloc_s = perf_counter() - t_alloc0
        rss_after = get_rss_mib()
        total_bytes = sum(len(p) for p in catalog)
        total_mib = total_bytes / (1024.0 ** 2)
        rss_delta_mib = rss_after - rss_before
        unique_check = len({id(p) for p in catalog}) == n_skus and catalog[0] != catalog[min(1, n_skus - 1)]

        # CPU 4-thread rapid switching: decode/load + score 1 image across n_sw distinct classes
        torch.set_num_threads(cpu_threads)
        # Warmup 2 switches
        for wi in range(min(2, n_sw)):
            b = load_rp_pca_bank(catalog[wi], cpu_dev) if is_rp else load_bank(catalog[wi], cpu_dev, compute_diagnostics=False)
            if is_rp:
                _ = score_rp_pca_bank(mock_toks_cpu, b, cpu_dev, out_size=(256, 256))
            else:
                _ = score_multiscale_bank(mock_toks_cpu, b, cpu_dev, out_size=(256, 256), blur_mode="gaussian_k3_s4")
            del b

        per_sw_cpu_ms: list[float] = []
        t0 = perf_counter()
        for idx in range(n_sw):
            ts0 = perf_counter()
            payload = catalog[idx]
            if is_rp:
                bank = load_rp_pca_bank(payload, cpu_dev)
                _ = score_rp_pca_bank(mock_toks_cpu, bank, cpu_dev, out_size=(256, 256))
            else:
                bank = load_bank(payload, cpu_dev, compute_diagnostics=False)
                _ = score_multiscale_bank(mock_toks_cpu, bank, cpu_dev, out_size=(256, 256), blur_mode="gaussian_k3_s4")
            per_sw_cpu_ms.append((perf_counter() - ts0) * 1000.0)
            del bank
        wall_cpu_s = perf_counter() - t0
        cpu_entry = {
            "threads": cpu_threads,
            "wall_s": round(wall_cpu_s, 3),
            "switches_per_sec": round(n_sw / max(wall_cpu_s, 1e-9), 2),
            "per_switch": summarize_ms(per_sw_cpu_ms),
        }

        gpu_entry: dict[str, Any] | None = None
        if cuda_dev is not None and mock_toks_gpu is not None:
            torch.cuda.empty_cache()
            for wi in range(min(3, n_sw)):
                b = load_rp_pca_bank(catalog[wi], cuda_dev) if is_rp else load_bank(catalog[wi], cuda_dev, compute_diagnostics=False)
                if is_rp:
                    _ = score_rp_pca_bank(mock_toks_gpu, b, cuda_dev, out_size=(256, 256))
                else:
                    _ = score_multiscale_bank(mock_toks_gpu, b, cuda_dev, out_size=(256, 256), blur_mode="gaussian_k3_s4")
                sync(cuda_dev)
                del b

            per_sw_gpu_ms: list[float] = []
            sync(cuda_dev)
            t0 = perf_counter()
            for idx in range(n_sw):
                ts0 = perf_counter()
                payload = catalog[idx]
                if is_rp:
                    bank = load_rp_pca_bank(payload, cuda_dev)
                    _ = score_rp_pca_bank(mock_toks_gpu, bank, cuda_dev, out_size=(256, 256))
                else:
                    bank = load_bank(payload, cuda_dev, compute_diagnostics=False)
                    _ = score_multiscale_bank(mock_toks_gpu, bank, cuda_dev, out_size=(256, 256), blur_mode="gaussian_k3_s4")
                sync(cuda_dev)
                per_sw_gpu_ms.append((perf_counter() - ts0) * 1000.0)
                del bank
            sync(cuda_dev)
            wall_gpu_s = perf_counter() - t0
            gpu_entry = {
                "wall_s": round(wall_gpu_s, 3),
                "switches_per_sec": round(n_sw / max(wall_gpu_s, 1e-9), 2),
                "per_switch": summarize_ms(per_sw_gpu_ms),
            }

        results["catalogs"][name] = {
            "single_kib": round(enc_obj["raw_bytes"] / 1024.0, 2),
            "total_serialized_mib": round(total_mib, 2),
            "rss_before_mib": round(rss_before, 2),
            "rss_after_mib": round(rss_after, 2),
            "rss_delta_mib": round(rss_delta_mib, 2),
            "alloc_s": round(alloc_s, 3),
            "distinct_payloads_verified": bool(unique_check),
            "cpu_switch": cpu_entry,
            "gpu_switch": gpu_entry,
        }
        print(
            f"  [Part B] {name}: {total_mib:.1f} MiB serialized | RSS delta {rss_delta_mib:.1f} MiB | "
            f"CPU-{cpu_threads}T {cpu_entry['switches_per_sec']:.1f} sw/s"
            + (f" | GPU {gpu_entry['switches_per_sec']:.1f} sw/s" if gpu_entry else ""),
            flush=True,
        )

        # Free catalog immediately (critical for PCA-FP16 ~1.53 GiB)
        del catalog
        gc.collect()
        if cuda_dev is not None:
            torch.cuda.empty_cache()

    torch.set_num_threads(orig_threads)
    return results


# --------------------------------------------------------------------------- Part C: Quantizers & CD
def _unpack_int4_to_int16(packed: np.ndarray, dim: int) -> torch.Tensor:
    p = torch.as_tensor(packed, dtype=torch.uint8)
    low = (p & 0x0F).to(torch.int16) - 8
    high = ((p >> 4) & 0x0F).to(torch.int16) - 8
    out = torch.empty((p.shape[0] * 2, p.shape[1]), dtype=torch.int16)
    out[0::2, :] = low
    out[1::2, :] = high
    return out[:dim, :]


def _quantize_rtn4_group(
    v_64: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Per-group symmetric signed INT4 RTN (group_size rows per FP16 scale per column)."""
    dim, cols = int(v_64.shape[0]), int(v_64.shape[1])
    n_groups = math.ceil(dim / group_size)
    v_hat = torch.empty_like(v_64)
    scales_fp16 = torch.empty((n_groups, cols), dtype=torch.float16)
    for g in range(n_groups):
        r0 = g * group_size
        r1 = min(dim, r0 + group_size)
        blk = v_64[r0:r1, :]
        sc_16 = (blk.abs().amax(dim=0) / 7.0).clamp_min(1e-7).to(torch.float32).to(torch.float16)
        sc_eff = sc_16.float().clamp_min(1e-7).to(torch.float64)
        q_blk = torch.round(blk / sc_eff[None, :]).clamp(-7.0, 7.0)
        v_hat[r0:r1, :] = q_blk * sc_eff[None, :]
        scales_fp16[g, :] = sc_16
    extra_bytes_per_col = (n_groups - 1) * 2
    return v_hat, scales_fp16, {"group_size": group_size, "n_groups": n_groups, "extra_scale_bytes_per_col": extra_bytes_per_col}


def _objective_tr_delta_h_delta(delta: torch.Tensor, h_mat: torch.Tensor) -> float:
    return float((delta * (h_mat @ delta)).sum().item())


def _coordinate_descent_int4(
    q_init: torch.Tensor,
    s_eff: torch.Tensor,
    v_64: torch.Tensor,
    h_mat: torch.Tensor,
    *,
    n_sweeps: int = 10,
    order_perm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Exact vectorized Coordinate Descent minimizing tr((Q*s - V)^T H (Q*s - V)) over Q in [-7, 7].

    Maintains residual R = H @ Delta so each row update across all m columns simultaneously is:
      q_new[i] = clip(round(q[i] - R[i] / (H[i, i] * s_eff)), -7, 7)
      d_val    = (q_new[i] - q[i]) * s_eff
      R       += outer(H[:, i], d_val)
    """
    dim, _ = int(v_64.shape[0]), int(v_64.shape[1])
    if order_perm is None:
        order_perm = torch.argsort(torch.diagonal(h_mat), descending=True)
    perm_list = order_perm.tolist()
    h_diag = torch.diagonal(h_mat)

    q = q_init.to(dtype=torch.float64).clone()
    delta = q * s_eff[None, :] - v_64
    r_mat = h_mat @ delta
    trace_objs: list[float] = [float((delta * r_mat).sum().item())]

    for _ in range(n_sweeps):
        for i in perm_list:
            h_ii = float(h_diag[i].item())
            q_i = q[i, :]
            q_star = q_i - r_mat[i, :] / (h_ii * s_eff)
            q_new = torch.round(q_star).clamp(-7.0, 7.0)
            dq = q_new - q_i
            if bool(dq.any()):
                d_val = dq * s_eff
                q[i, :] = q_new
                delta[i, :] += d_val
                r_mat.addr_(h_mat[:, i], d_val)
        # Re-sync residual once per sweep to eliminate float64 drift completely
        r_mat = h_mat @ delta
        trace_objs.append(float((delta * r_mat).sum().item()))

    return q.to(dtype=torch.int16), trace_objs


def benchmark_part_c_encode_cost(
    spectra: list,
    mus_f64: list[torch.Tensor],
    covs_f64: list[torch.Tensor],
    *,
    budgets_kib: tuple[float, ...] = (64.0, 16.0),
    n_repeats: int = 5,
    cpu_threads: int = 4,
    n_cd_sweeps: int = 10,
) -> dict[str, Any]:
    """Part C: Pure offline encode cost & exact objective/energy audits on CPU 4-thread."""
    from lasq_ad.bank import SubspaceCodecConfig, allocate_columns_for_budget, principal_angle_sin_max
    from lasq_ad.pca import select_basis
    from lasq_ad.quantizers import (
        S2_GAMMA,
        _build_hessian_in_transform_space,
        _choose_s1_clipped_scales,
        _pack_int4_signed,
        quantize_int4_columns,
    )
    from lasq_ad.rotation import dct2_matrix
    from experiments.baselines import encode_and_load_rp_pca_tight

    cpu = torch.device("cpu")
    orig_threads = torch.get_num_threads()
    torch.set_num_threads(cpu_threads)

    out: dict[str, Any] = {"cpu_threads": cpu_threads, "n_cd_sweeps": n_cd_sweeps, "budgets": {}}

    for budget_kib in budgets_kib:
        b_key = f"{int(budget_kib)}kib"
        budget_bytes = int(round(budget_kib * 1024))
        cfg = SubspaceCodecConfig(
            side_mode="minor", codec="int4_dct", minor_strategy="contiguous",
            use_qr=True, budget_bytes=budget_bytes, allocation_mode="equal",
        )
        caps, _ = allocate_columns_for_budget(spectra, cfg)
        scale_data = []
        for s_idx, (sp, cap) in enumerate(zip(spectra, caps, strict=True)):
            _, u_true, _ = select_basis(sp, "minor", max_cols=cap, minor_strategy="contiguous")
            dim, m = int(u_true.shape[0]), int(u_true.shape[1])
            c_d_64 = dct2_matrix(dim, dtype=torch.float64)
            u_64 = u_true.double()
            v_64 = c_d_64 @ u_64
            h_mat = _build_hessian_in_transform_space(
                covs_f64[s_idx], transform="left_dct", gamma=S2_GAMMA,
                hessian_mode="full", offdiag_lambda=1.0,
            )
            cov_cpu = 0.5 * (covs_f64[s_idx] + covs_f64[s_idx].T)
            true_energy = float((u_64 * (cov_cpu @ u_64)).sum().item())
            perm = torch.argsort(torch.diagonal(h_mat), descending=True)
            scale_data.append({
                "dim": dim, "m": m, "u_true": u_true, "u_64": u_64,
                "v_64": v_64, "c_d_64": c_d_64, "h_mat": h_mat,
                "cov_64": cov_cpu, "true_energy": true_energy, "perm": perm,
            })

        def _audit_scale(sd: dict[str, Any], v_hat_64: torch.Tensor) -> dict[str, float]:
            delta = v_hat_64 - sd["v_64"]
            obj = _objective_tr_delta_h_delta(delta, sd["h_mat"])
            u_hat = sd["c_d_64"].T @ v_hat_64
            q_hat, _ = torch.linalg.qr(u_hat.float(), mode="reduced")
            q_64 = q_hat.double()
            hat_energy = float((q_64 * (sd["cov_64"] @ q_64)).sum().item())
            energy_ratio = hat_energy / max(sd["true_energy"], 1e-18)
            sin_max = principal_angle_sin_max(sd["u_true"], q_hat)
            return {
                "obj_tr_dHd": obj,
                "energy_ratio": energy_ratio,
                "sin_theta_max": sin_max,
            }

        def _run_int4_variant(variant: str, *, do_audit: bool = True) -> tuple[list[dict[str, Any]], list[list[float]]]:
            audits = []
            cd_traces: list[list[float]] = []
            for s_idx, sd in enumerate(scale_data):
                if variant == "rtn4_peak":
                    # Pure LDCT + peak scale + round + pack (no unused Hessian build)
                    u_32 = sd["u_true"].float().cpu()
                    v_32 = dct2_matrix(sd["dim"], dtype=torch.float32) @ u_32
                    sc_fp16 = (v_32.abs().amax(dim=0) / 7.0).clamp_min(1e-7).to(torch.float16)
                    s_eff = sc_fp16.float().clamp_min(1e-7).double()
                    v_64_local = dct2_matrix(sd["dim"], dtype=torch.float64) @ sd["u_64"]
                    q_nat = torch.round(v_64_local / s_eff[None, :]).clamp(-7.0, 7.0).to(torch.int16)
                    _ = _pack_int4_signed(q_nat, sc_fp16)
                    if do_audit:
                        v_hat = q_nat.double() * s_eff[None, :]
                        audits.append(_audit_scale(sd, v_hat))
                elif variant == "rtn4_mse_clip":
                    # Pure LDCT + S1 MSE-clip scale search + round + pack (no unused Hessian build)
                    u_32 = sd["u_true"].float().cpu()
                    v_32 = dct2_matrix(sd["dim"], dtype=torch.float32) @ u_32
                    sc_fp16, _ = _choose_s1_clipped_scales(v_32, weights_d=None)
                    s_eff = sc_fp16.float().clamp_min(1e-7).double()
                    v_64_local = dct2_matrix(sd["dim"], dtype=torch.float64) @ sd["u_64"]
                    q_nat = torch.round(v_64_local / s_eff[None, :]).clamp(-7.0, 7.0).to(torch.int16)
                    _ = _pack_int4_signed(q_nat, sc_fp16)
                    if do_audit:
                        v_hat = q_nat.double() * s_eff[None, :]
                        audits.append(_audit_scale(sd, v_hat))
                elif variant == "rtn4_group64":
                    # Pure LDCT + group-64 scales + round + pack (no unused Hessian build)
                    v_64_local = dct2_matrix(sd["dim"], dtype=torch.float64) @ sd["u_64"]
                    v_hat, sc_g16, ginfo = _quantize_rtn4_group(v_64_local, group_size=64)
                    # Pack nibbles using first row of group scales for encode timing parity
                    q_dummy = torch.zeros((sd["dim"], sd["m"]), dtype=torch.int16)
                    for g in range(ginfo["n_groups"]):
                        r0 = g * 64
                        r1 = min(sd["dim"], r0 + 64)
                        sc_eff = sc_g16[g].float().clamp_min(1e-7).double()
                        q_dummy[r0:r1, :] = torch.round(v_64_local[r0:r1, :] / sc_eff[None, :]).clamp(-7.0, 7.0).to(torch.int16)
                    _ = _pack_int4_signed(q_dummy, sc_g16[0])
                    if do_audit:
                        a = _audit_scale(sd, v_hat)
                        a.update(ginfo)
                        audits.append(a)
                elif variant == "gptq4_1pass":
                    packed, sc_np, _ = quantize_int4_columns(
                        sd["u_true"], covs_f64[s_idx], transform="left_dct", solver="gptq", use_s1_clip=False
                    )
                    if do_audit:
                        s_eff = torch.as_tensor(sc_np, dtype=torch.float32).clamp_min(1e-7).double()
                        q_int = _unpack_int4_to_int16(packed, sd["dim"]).double()
                        v_hat = q_int * s_eff[None, :]
                        audits.append(_audit_scale(sd, v_hat))
                elif variant in ("gptq4_cd10", "rtn4_cd10"):
                    init_solver = "gptq" if variant == "gptq4_cd10" else "rtn"
                    packed0, sc_np, _ = quantize_int4_columns(
                        sd["u_true"], covs_f64[s_idx], transform="left_dct", solver=init_solver, use_s1_clip=False
                    )
                    s_fp16 = torch.as_tensor(sc_np, dtype=torch.float16)
                    s_eff = s_fp16.float().clamp_min(1e-7).double()
                    q0 = _unpack_int4_to_int16(packed0, sd["dim"])
                    q_cd, trace = _coordinate_descent_int4(
                        q0, s_eff, sd["v_64"], sd["h_mat"], n_sweeps=n_cd_sweeps, order_perm=sd["perm"]
                    )
                    _ = _pack_int4_signed(q_cd, s_fp16)
                    if do_audit:
                        v_hat = q_cd.double() * s_eff[None, :]
                        cd_traces.append(trace)
                        audits.append(_audit_scale(sd, v_hat))
                else:
                    raise ValueError(f"Unknown variant: {variant}")
            return audits, cd_traces

        variant_list = ("rtn4_peak", "rtn4_mse_clip", "rtn4_group64", "gptq4_1pass", "gptq4_cd10", "rtn4_cd10")
        b_res: dict[str, Any] = {
            "budget_kib": budget_kib,
            "cols_per_scale": list(caps),
            "methods": {},
        }

        for variant in variant_list:
            # Warmup + capture exact objective & monotonicity (outside timed loop)
            audits, cd_traces = _run_int4_variant(variant, do_audit=True)
            samples: list[float] = []
            for _ in range(n_repeats):
                t0 = perf_counter()
                _ = _run_int4_variant(variant, do_audit=False)
                samples.append((perf_counter() - t0) * 1000.0)

            obj_sum = sum(a["obj_tr_dHd"] for a in audits)
            er_mean = float(np.mean([a["energy_ratio"] for a in audits]))
            sin_max = max(a["sin_theta_max"] for a in audits)

            entry: dict[str, Any] = {
                "encode": summarize_ms(samples),
                "obj_tr_dHd_sum": round(obj_sum, 6),
                "obj_per_scale": [round(a["obj_tr_dHd"], 6) for a in audits],
                "energy_ratio_mean": round(er_mean, 4),
                "energy_ratio_per_scale": [round(a["energy_ratio"], 4) for a in audits],
                "sin_theta_max": round(sin_max, 4),
            }
            if variant == "rtn4_group64":
                extra_b = sum(a["extra_scale_bytes_per_col"] * sd["m"] for a, sd in zip(audits, scale_data, strict=True))
                entry["extra_scale_bytes_total"] = int(extra_b)
                entry["extra_scale_bytes_per_col"] = int(audits[0]["extra_scale_bytes_per_col"])
            if cd_traces:
                monotone_ok = all(
                    tr[k] <= tr[k - 1] + 1e-12 * max(1.0, tr[0])
                    for tr in cd_traces
                    for k in range(1, len(tr))
                )
                obj_init_sum = sum(tr[0] for tr in cd_traces)
                obj_final_sum = sum(tr[-1] for tr in cd_traces)
                entry["cd_monotone"] = bool(monotone_ok)
                entry["cd_obj_init_sum"] = round(obj_init_sum, 6)
                entry["cd_obj_final_sum"] = round(obj_final_sum, 6)
                entry["cd_reduction_pct"] = round(100.0 * (1.0 - obj_final_sum / max(obj_init_sum, 1e-18)), 3)
                entry["cd_traces_sum"] = [round(sum(tr[k] for tr in cd_traces), 6) for k in range(len(cd_traces[0]))]
                if not monotone_ok:
                    raise RuntimeError(f"CD monotonicity violated for {variant} at {b_key}!")

            b_res["methods"][variant] = entry
            print(
                f"  [Part C {b_key}] {variant:15s}: p50={entry['encode']['median_ms']:7.2f} ms | "
                f"tr(dHd)={obj_sum:10.4f} | E_hat/E_true={er_mean:7.3f}"
                + (f" | CD -{entry['cd_reduction_pct']:.2f}% (mono={entry['cd_monotone']})" if cd_traces else ""),
                flush=True,
            )

        # RP-PCA-Tight-FP16 at matching budget
        rp_key = f"rp_pca_tight_{int(budget_kib)}k"
        rp_obj = encode_and_load_rp_pca_tight(mus_f64, covs_f64, budget_kib=budget_kib, device=cpu)
        rp_samples: list[float] = []
        for _ in range(n_repeats):
            t0 = perf_counter()
            _ = encode_and_load_rp_pca_tight(mus_f64, covs_f64, budget_kib=budget_kib, device=cpu)
            rp_samples.append((perf_counter() - t0) * 1000.0)
        b_res["methods"][rp_key] = {
            "encode": summarize_ms(rp_samples),
            "file_kib": round(rp_obj["raw_bytes"] / 1024.0, 2),
            "d_rp_per_scale": list(rp_obj["d_rp_per_scale"]),
            "cols_per_scale": list(rp_obj["cols_per_scale"]),
            "sides_per_scale": list(rp_obj["sides_per_scale"]),
        }
        print(
            f"  [Part C {b_key}] {rp_key:15s}: p50={b_res['methods'][rp_key]['encode']['median_ms']:7.2f} ms | "
            f"d_rp={rp_obj['d_rp_per_scale']} | cols={rp_obj['cols_per_scale']}",
            flush=True,
        )

        out["budgets"][b_key] = b_res

    torch.set_num_threads(orig_threads)
    return out


def build_markdown_report(summary: dict[str, Any]) -> str:
    env = summary["env"]
    md = [
        "# Tier 5 Systems Benchmark: CPU Latency, 1,000-SKU Catalog, & Offline Encode Cost",
        "",
        f"- CPU: `{env['cpu']}` | GPU: `{env['gpu']}` | PyTorch: `{env['torch']}` | Elapsed: `{summary['elapsed_min']} min`",
        "",
        "## Part A1: CPU Inference & Class-Switch Latency (Synthetic dual-scale D=768, out=256x256)",
        "| Threads | Codec | File (KiB) | Decoded RAM (KiB) | Switch p50 / p95 / IQR (ms) | Scoring p50 / p95 / IQR (ms) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for tk, cmap in summary["part_a_cpu"]["codecs"].items():
        nt = tk.split("_")[1]
        for cname, v in cmap.items():
            sw, sc = v["switch"], v["scoring"]
            md.append(
                f"| {nt} | `{cname}` | {v['file_kib']:.1f} | {v['decoded_bank_ram_kib']:.1f} | "
                f"{sw['median_ms']:.2f} / {sw['p95_ms']:.2f} / {sw['iqr_ms']:.2f} | "
                f"{sc['median_ms']:.2f} / {sc['p95_ms']:.2f} / {sc['iqr_ms']:.2f} |"
            )

    if summary["part_a_cpu"]["backbones"]:
        md += [
            "",
            "## Part A2: DINOv2 CPU Forward Latency (FP32, blocks 5..8 mean, 392+784 px)",
            "| Backbone | Threads | p50 (ms) | p95 (ms) | IQR (ms) |",
            "|---|---:|---:|---:|---:|",
        ]
        for bname, tmap in summary["part_a_cpu"]["backbones"].items():
            for tk, v in tmap.items():
                md.append(
                    f"| `{bname}` | {tk.split('_')[1]} | {v['median_ms']:.1f} | {v['p95_ms']:.1f} | {v['iqr_ms']:.1f} |"
                )

    pb = summary["part_b_multisku"]
    md += [
        "",
        f"## Part B: {pb['n_skus']}-SKU Catalog Resident RAM & Rapid Switching ({pb['n_switches']} classes)",
        "| Codec | Single (KiB) | Total Ser. (MiB) | RSS Delta (MiB) | CPU-4T (s) | CPU sw/s | GPU (s) | GPU sw/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, v in pb["catalogs"].items():
        gs = f"{v['gpu_switch']['wall_s']:.3f}" if v["gpu_switch"] else "—"
        gr = f"{v['gpu_switch']['switches_per_sec']:.1f}" if v["gpu_switch"] else "—"
        md.append(
            f"| `{cname}` | {v['single_kib']:.1f} | {v['total_serialized_mib']:.2f} | "
            f"{v['rss_delta_mib']:.2f} | {v['cpu_switch']['wall_s']:.3f} | {v['cpu_switch']['switches_per_sec']:.1f} | "
            f"{gs} | {gr} |"
        )

    md += [
        "",
        "## Part C: Pure Offline Encode Cost (CPU 4-thread, 2 scales, D=768)",
    ]
    for bkey, bval in summary["part_c_encode_cost"]["budgets"].items():
        md += [
            f"### Budget: {bkey} (`cols_per_scale={bval['cols_per_scale']}`)",
            "| Method | Encode p50 (ms) | IQR (ms) | `tr(d^T H_g d)` | Energy Ratio | `sin(theta_max)` | Notes |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for mname, v in bval["methods"].items():
            enc = v["encode"]
            if "obj_tr_dHd_sum" in v:
                note = ""
                if "cd_reduction_pct" in v:
                    note = f"CD -{v['cd_reduction_pct']:.2f}% (mono={v['cd_monotone']})"
                elif "extra_scale_bytes_per_col" in v:
                    note = f"+{v['extra_scale_bytes_per_col']} B/col scale metadata"
                md.append(
                    f"| `{mname}` | {enc['median_ms']:.2f} | {enc['iqr_ms']:.2f} | "
                    f"{v['obj_tr_dHd_sum']:.4f} | {v['energy_ratio_mean']:.4f} | {v['sin_theta_max']:.4f} | {note} |"
                )
            else:
                md.append(
                    f"| `{mname}` | {enc['median_ms']:.2f} | {enc['iqr_ms']:.2f} | — | — | — | "
                    f"d_rp={v['d_rp_per_scale']}, cols={v['cols_per_scale']} |"
                )
        md.append("")

    # Ready-to-paste LaTeX snippets
    md += [
        "## Ready-to-Paste LaTeX Table: 1,000-SKU Catalog Scaling",
        "```latex",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Method & Serialized (MiB) & Host RSS $\\Delta$ (MiB) & CPU-4T (sw/s) & GPU (sw/s) & Single (KiB)\\\\",
        "\\midrule",
    ]
    for cname, v in pb["catalogs"].items():
        gr = f"{v['gpu_switch']['switches_per_sec']:.1f}" if v["gpu_switch"] else "---"
        latex_name = cname.replace("_", "\\_")
        md.append(
            f"\\texttt{{{latex_name}}} & {v['total_serialized_mib']:.1f} & {v['rss_delta_mib']:.1f} & "
            f"{v['cpu_switch']['switches_per_sec']:.1f} & {gr} & {v['single_kib']:.1f}\\\\"
        )
    md += [
        "\\bottomrule",
        "\\end{tabular}",
        "```",
        "",
        "## Ready-to-Paste LaTeX Table: Offline Quantizer Encode Cost (64 KiB, CPU 4T)",
        "```latex",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Quantizer & Encode p50 (ms) & $\\operatorname{tr}(\\Delta^\\top H_\\gamma \\Delta)$ & Energy Ratio & $\\sin\\theta_{\\max}$\\\\",
        "\\midrule",
    ]
    if "64kib" in summary["part_c_encode_cost"]["budgets"]:
        for mname, v in summary["part_c_encode_cost"]["budgets"]["64kib"]["methods"].items():
            if "obj_tr_dHd_sum" not in v:
                continue
            latex_name = mname.replace("_", "\\_")
            md.append(
                f"\\texttt{{{latex_name}}} & {v['encode']['median_ms']:.2f} & "
                f"{v['obj_tr_dHd_sum']:.4f} & {v['energy_ratio_mean']:.4f} & {v['sin_theta_max']:.4f}\\\\"
            )
    md += [
        "\\bottomrule",
        "\\end{tabular}",
        "```",
    ]
    return "\n".join(md) + "\n"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-skus", type=int, default=1000)
    ap.add_argument("--n-switches", type=int, default=200)
    ap.add_argument("--n-warmup", type=int, default=5)
    ap.add_argument("--n-iters", type=int, default=20)
    ap.add_argument("--n-switch-reps", type=int, default=15)
    ap.add_argument("--n-enc-warmup", type=int, default=2)
    ap.add_argument("--n-enc-iters", type=int, default=5)
    ap.add_argument("--n-codec-repeats", type=int, default=5)
    ap.add_argument("--n-cd-sweeps", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="Fast smoke test (~15-30s)")
    ap.add_argument("--repo-dir", type=str, default="", help="Optional local repo path (skip git clone)")
    ap.add_argument("--mock-encoder", action="store_true", help="Skip DINOv2 CPU forward timing")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.quick:
        n_skus = 100
        n_switches = 20
        n_warmup = 2
        n_iters = 5
        n_switch_reps = 4
        n_enc_warmup = 1
        n_enc_iters = 2
        n_codec_repeats = 2
    else:
        n_skus = args.n_skus
        n_switches = args.n_switches
        n_warmup = args.n_warmup
        n_iters = args.n_iters
        n_switch_reps = args.n_switch_reps
        n_enc_warmup = args.n_enc_warmup
        n_enc_iters = args.n_enc_iters
        n_codec_repeats = args.n_codec_repeats

    ensure_deps_and_repo(Path(args.repo_dir) if args.repo_dir else None, install_deps=not args.mock_encoder)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    cpu_name = platform.processor() or platform.machine()
    print(f"CPU: {cpu_name} | GPU: {gpu_name} | PyTorch: {torch.__version__} | Quick: {args.quick}", flush=True)

    t_start = perf_counter()
    from lasq_ad.bank import encode_bank
    from experiments.baselines import encode_and_load_rp_pca_tight

    print("Generating synthetic dual-scale spectra (D=768, k_392~580, k_784~550) on CPU ...", flush=True)
    spectra, mus_f64, covs_f64 = make_synthetic_spectra_and_covs(
        torch.device("cpu"), d=768, target_ranks=(580, 550), seed=42
    )
    print(f"  Synthetic k_top: {[int(sp.k_top) for sp in spectra]} | dims: {[int(sp.dim) for sp in spectra]}", flush=True)

    encoded_banks = {
        "lasq_64k_qr": encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_f64, use_qr=True, side_mode="minor"),
        "lasq_64k_no_qr": encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_f64, use_qr=False, side_mode="minor"),
        "comp_int8_256k": encode_bank(spectra, "Comp-INT8", budget_kib=256.0, covs=covs_f64, use_qr=True, side_mode="minor"),
        "pca_fp16": encode_bank(spectra, "PCA-FP16", budget_kib=None, covs=covs_f64, use_qr=True, side_mode="top"),
        "rp_pca_tight_64k": encode_and_load_rp_pca_tight(mus_f64, covs_f64, budget_kib=64.0, device=torch.device("cpu")),
    }

    print("Running Part A: CPU inference & class-switch latency (1T & 4T) ...", flush=True)
    part_a = benchmark_part_a_cpu(
        encoded_banks,
        thread_counts=(1, 4),
        n_warmup=n_warmup,
        n_iters=n_iters,
        n_switch_reps=n_switch_reps,
        mock_encoder=args.mock_encoder,
        n_enc_warmup=n_enc_warmup,
        n_enc_iters=n_enc_iters,
    )

    print(f"Running Part B: {n_skus}-SKU catalog RAM & {n_switches}-class rapid switching ...", flush=True)
    part_b = benchmark_part_b_multisku(
        encoded_banks, n_skus=n_skus, n_switches=n_switches, cpu_threads=4
    )

    print("Running Part C: Pure offline encode cost (GPTQ vs CD-10 vs Stronger RTN) ...", flush=True)
    part_c = benchmark_part_c_encode_cost(
        spectra, mus_f64, covs_f64,
        budgets_kib=(64.0, 16.0),
        n_repeats=n_codec_repeats,
        cpu_threads=4,
        n_cd_sweeps=args.n_cd_sweeps,
    )

    summary = {
        "quick": bool(args.quick),
        "mock_encoder": bool(args.mock_encoder),
        "elapsed_min": round((perf_counter() - t_start) / 60.0, 2),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu": cpu_name,
            "gpu": gpu_name,
            "cpu_count": platform.uname().processor or "",
        },
        "synthetic_k_top": [int(sp.k_top) for sp in spectra],
        "part_a_cpu": part_a,
        "part_b_multisku": part_b,
        "part_c_encode_cost": part_c,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_text = build_markdown_report(summary)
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
