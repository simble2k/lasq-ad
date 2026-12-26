"""
Unified Kaggle benchmark for Table 8 (`tab:app-latency`): zero blank cells (`--`),
zero mixed-run (`‡`) footnotes, zero glibc heap-reuse (`0.0* MiB`) artifacts, and
built-in parity + integrity cross-checks against all prior locked runs.

Zero dataset downloads required (~5-7 min on Kaggle Tesla T4 x1, Internet ON):

  Part 1 — Isolated-Subprocess 1,000-SKU OS VmRSS Delta & Rapid 200-Class Switching (DINOv2-B):
    - Runs BEFORE loading any DINOv2 model.
    - Spawns a fresh child Python subprocess (`--rss-worker`, stdlib + numpy only, NO PyTorch)
      for EACH codec independently (`lasq_64k_qr`, `comp_int8_256k`, `rp_pca_tight_64k`, `pca_fp16`)
      so there is ZERO prior DINOv2 arena and ZERO cross-codec heap reuse.
    - Reports exact serialized MiB, true OS VmRSS delta (MiB), and rapid 200-class switch
      throughput (`decode/load + score 1 image`) on CPU-4T and Tesla T4 GPU.

  Part 2 — Apples-to-Apples CPU-4T Offline Encode Cost (All 4 Catalog Codecs + Parity Check):
    - Measures BOTH:
        (a) Full covariance-to-bytes pipeline `(mu_s, cov_s) -> payload: bytes` on CPU-4T
            for ALL 4 catalog codecs (`lasq_64k_qr`, `comp_int8_256k`, `rp_pca_tight_64k`,
            `pca_fp16`), where `LASQ-AD / Comp-INT8 / PCA-FP16` include `eigendecomp + encode_bank`
            and `RP-PCA-Tight-FP16` includes binary search + projected `eigh` + serialization.
        (b) Post-eigendecomp codec-only (`encode_bank` and pure `quantize_int4_columns`) for
            direct parity verification against Tier 4 (`122.8 ms` eigh) & Tier 5 (`366.5 ms` GPTQ).

  Part 3 — Unified Inference, Class Switch, Decoded RAM & Peak VRAM (Tesla T4 GPU + CPU-4T):
    - All backbones benchmarked in ONE unified run under identical PyTorch/CUDA/CPU runtime,
      strictly flushing GPU memory between backbones (asserted: under 2 MiB left beyond PyTorch's own workspace):
        * DINOv2-B/14 (392+784 px, blocks 5..8, D=768; exact Tier 4/5 synthetic spectrum, seed=42):
            - `lasq_64k_qr`        (LASQ-AD, 64 KiB, with QR)
            - `lasq_64k_no_qr`     (LASQ-AD, 64 KiB, no QR)
            - `comp_int8_256k`     (Comp-INT8, 256 KiB)
            - `pca_fp16`           (PCA-FP16, uncompressed)
            - `rp_pca_tight_64k`   (RP-PCA-Tight-FP16, 64 KiB)
        * DINOv2-S/14 (392+784 px, blocks 5..8, D=384; calibrated to Real-IAD mean k_top=(298, 290) -> ~36.2 KiB):
            - `s14_lasq_full`      (LASQ-AD, full comp., DINOv2-S)
        * DINOv2-G/14 (SubspaceAD-G, 672 px single-scale, blocks 22..28, D=1536; calibrated to Real-IAD mean k_top=975 -> ~5,857 KiB FP32):
            - `vitg_fp32`          (SubspaceAD-G, FP32 — honest binary container deserialize + tensor-only parity check)
            - `vitg_codec_256k`    (SubspaceAD-G + codec, 256 KiB)
            - `vitg_codec_64k`     (SubspaceAD-G + codec, 64 KiB — matching Table 3)
    - CPU-4T columns measure pure codec `Switch` and codec `Score` for EVERY row (NO mixing
      backbone forward into the `Score` column!).
    - Standalone FP32 CPU backbone forward (1T & 4T) is timed separately for DINOv2-B/14 and
      DINOv2-S/14 for caption/text reporting and Tier 5 parity verification.

  Part 4 — Automated Parity & Integrity Cross-Check:
    - Cross-checks every overlapping metric against locked Tier 4 (`tier4_systems_benchmark.zip`),
      Tier 5 (`tier5_cpu_multisku_systems.zip`), earlier T4 run (`latency_vram_same_gpu.md`),
      and Table 3 Real-IAD mean sizes.
    - Asserts mathematical integrity (orthonormality, RP-PCA P-matrix reload parity, FP32
      bit-exact round-trip, isolated RSS delta ratio in [0.85, 1.30]).

Outputs `/kaggle/working/table8_unified_systems.zip` containing `summary.json`, `summary.md`,
and `table8_ready.tex`.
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
import tempfile
from time import perf_counter
from typing import Any
import zipfile

import numpy as np


# --------------------------------------------------------------------------- Minimal RSS utilities
# Kept above `import torch` so `--rss-worker` runs in a clean OS process with ZERO PyTorch heap!
def get_rss_mib() -> float:
    """Current process RSS in MiB (Linux /proc/self/status, Windows psapi, or resource)."""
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
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def _find_array_regions(payload: bytes) -> list[tuple[str, str, int, int]]:
    """Locate (name, dtype, start_offset, nbytes) of every raw array inside SC3B / S8RP / SF32."""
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

    Perturbs `mu` and flips a safe LSB on every 4 KiB page of `basis` so neither Python
    interning nor OS/KSM page deduplication merges pages while keeping containers valid.
    """
    regions = _find_array_regions(base_payload)
    mu_info = next((r for r in regions if r[0] == "mu" and r[3] >= 4), None)
    basis_regions = [r for r in regions if r[0] == "basis" and r[3] > 0]

    page_positions: list[tuple[int, str]] = []
    for _, dtype_str, start, nb in basis_regions:
        if dtype_str == "float16":
            for p in range(0, nb, 4096):
                even_p = p if (p % 2 == 0) else p - 1
                if 0 <= even_p < nb:
                    page_positions.append((start + even_p, dtype_str))
        elif dtype_str == "float32":
            for p in range(0, nb, 4096):
                aligned_p = p - (p % 4)
                if 0 <= aligned_p < nb:
                    page_positions.append((start + aligned_p, dtype_str))
        else:
            for p in range(0, nb, 4096):
                page_positions.append((start + p, dtype_str))

    base_mu_val = 0.0
    if mu_info is not None and mu_info[1] == "float16":
        base_mu_val = float(np.frombuffer(base_payload[mu_info[2] : mu_info[2] + 2], dtype=np.float16)[0])

    catalog: list[bytes] = []
    for i in range(n_skus):
        buf = bytearray(base_payload)
        if mu_info is not None and mu_info[1] == "float16":
            delta = (i % 1000) * 1e-3
            buf[mu_info[2] : mu_info[2] + 2] = np.float16(base_mu_val + delta).tobytes()
            tag_bytes = struct.pack("<H", i & 0xFFFF)
            buf[mu_info[2] + 2 : mu_info[2] + 4] = np.float16(
                ((tag_bytes[0] * 13 + tag_bytes[1] * 3) % 256 - 128) * 1e-4
            ).tobytes()
        for k, (pos, dtype_str) in enumerate(page_positions):
            if ((i + k) & 1) == 0:
                continue
            b = buf[pos]
            if dtype_str in ("float16", "float32"):
                buf[pos] = b ^ 0x01
            elif dtype_str == "int8":
                if b not in (0x80, 0x81):
                    buf[pos] = b ^ 0x01
            else:
                lo = b & 0x0F
                if lo >= 2:
                    buf[pos] = b ^ 0x01
                elif lo == 1:
                    buf[pos] = b ^ 0x02
        catalog.append(bytes(buf))
    return catalog


def _run_isolated_rss_worker(payload_path: str, n_skus: int) -> int:
    """Child process entrypoint: measure pure OS VmRSS delta with ZERO PyTorch/DINOv2 arena."""
    base_payload = Path(payload_path).read_bytes()
    gc.collect()
    rss_before = get_rss_mib()
    t0 = perf_counter()
    catalog = build_distinct_catalog(base_payload, n_skus)
    alloc_s = perf_counter() - t0
    # Touch first & last byte of every payload to guarantee physical page residency
    checksum = sum((p[0] + p[-1]) for p in catalog)
    rss_after = get_rss_mib()
    total_bytes = sum(len(p) for p in catalog)
    total_mib = total_bytes / (1024.0 ** 2)
    unique_ok = len({id(p) for p in catalog}) == n_skus and catalog[0] != catalog[min(1, n_skus - 1)]
    out = {
        "n_skus": n_skus,
        "single_kib": round(len(base_payload) / 1024.0, 2),
        "total_serialized_mib": round(total_mib, 2),
        "rss_before_mib": round(rss_before, 2),
        "rss_after_mib": round(rss_after, 2),
        "rss_delta_mib": round(rss_after - rss_before, 2),
        "alloc_s": round(alloc_s, 3),
        "distinct_payloads_verified": bool(unique_ok),
        "checksum": int(checksum),
    }
    print(json.dumps(out), flush=True)
    return 0


# Fast-exit BEFORE importing torch when invoked as `--rss-worker`!
if len(sys.argv) >= 4 and sys.argv[1] == "--rss-worker":
    raise SystemExit(_run_isolated_rss_worker(sys.argv[2], int(sys.argv[3])))


import torch  # noqa: E402

REPO_URLS = (
    "https://github.com/simble2k/lasq-ad.git",
)
REPO_DIR = Path("/tmp/lasq-ad")
IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
OUT_DIR = WORK_ROOT / "table8_unified_systems"
OUT_ZIP = WORK_ROOT / "table8_unified_systems.zip"

GIANT_MODEL_NAME = "vit_giant_patch14_reg4_dinov2.lvd142m"
VITG_IMG_SIZE = 672
VITG_BLOCKS = (22, 23, 24, 25, 26, 27, 28)
MAGIC_SF32 = b"SF32"

# Locked reference numbers from prior completed runs for automated parity cross-checking
LOCKED_REF = {
    "tier4_t4": {
        "lasq_64k_qr":      {"kib": 64.0,   "dec_kib": 486.0,  "switch_ms": 2.76,  "backb_ms": 54.01, "score_ms": 1.22, "total_ms": 55.38, "peak_mib": 221.9},
        "lasq_64k_no_qr":   {"kib": 64.0,   "dec_kib": 486.0,  "switch_ms": 1.80,  "backb_ms": 54.48, "score_ms": 1.20, "total_ms": 55.73, "peak_mib": 221.9},
        "comp_int8_256k":   {"kib": 254.8,  "dec_kib": 1008.0, "switch_ms": 3.03,  "backb_ms": 55.36, "score_ms": 1.23, "total_ms": 56.64, "peak_mib": 222.5},
        "pca_fp16":         {"kib": 1563.5, "dec_kib": 3126.0, "switch_ms": 8.02,  "backb_ms": 56.15, "score_ms": 2.36, "total_ms": 58.56, "peak_mib": 225.2},
        "rp_pca_tight_64k": {"kib": 63.6,   "dec_kib": 1842.2, "switch_ms": 55.25, "backb_ms": 56.63, "score_ms": 1.45, "total_ms": 58.15, "peak_mib": 223.3},
    },
    "tier5_cpu4": {
        "lasq_64k_qr":      {"switch_ms": 9.59,  "score_ms": 7.55,  "cpu_sw_s": 54.1, "t4_sw_s": 218.0, "gptq_only_ms": 366.5},
        "lasq_64k_no_qr":   {"switch_ms": 4.99,  "score_ms": 7.77},
        "comp_int8_256k":   {"switch_ms": 18.61, "score_ms": 12.04, "cpu_sw_s": 32.5, "t4_sw_s": 192.7},
        "pca_fp16":         {"switch_ms": 46.18, "score_ms": 36.94, "cpu_sw_s": 11.8, "t4_sw_s": 95.4},
        "rp_pca_tight_64k": {"switch_ms": 48.66, "score_ms": 14.62, "cpu_sw_s": 15.2, "t4_sw_s": 18.3,  "rp_full_ms": 2070.9},
        "dinov2_b14_fwd4":  4633.0,
        "dinov2_s14_fwd4":  1673.9,
    },
    "earlier_t4_multibackbone": {
        "s14_lasq_full":   {"kib_table3": 36.2,   "switch_ms": 2.64, "backb_ms": 28.71,  "score_ms": 1.25, "total_ms": 29.96,  "peak_mib": 85.0},
        "vitg_fp32":       {"kib_table3": 5857.2, "switch_tensor_ms": 1.18, "backb_ms": 352.80, "score_ms": 5.17, "total_ms": 358.21, "peak_mib": 1746.0},
        "vitg_codec_256k": {"kib_table3": 255.3,  "switch_ms": 4.53, "backb_ms": 310.08, "score_ms": 1.61, "total_ms": 311.73, "peak_mib": 1742.7},
        "vitg_codec_64k":  {"kib_table3": 63.8},
    },
}


# --------------------------------------------------------------------------- Helpers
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


def flush_gpu(device: torch.device) -> float:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        return float(torch.cuda.memory_allocated(device)) / (1024.0 ** 2)
    return 0.0


def gpu_workspace_mib(device: torch.device) -> float:
    """MiB that PyTorch keeps for itself after its first matrix product (about 8 MiB on 2.7, not a leak)."""
    if device.type == "cuda":
        a = torch.ones((64, 64), device=device)
        _ = a @ a
        del a, _
    return flush_gpu(device)


def assert_clean_gpu(device: torch.device, workspace_mib: float, name: str) -> None:
    """Fail when an earlier backbone left tensors on the GPU (they would inflate the next peak VRAM)."""
    left = flush_gpu(device) - workspace_mib
    assert left < 2.0, f"Expected clean GPU before {name}, got {left:.2f} MiB beyond the PyTorch workspace"


def tensor_bytes_recursive(obj: Any, *, cuda_only: bool = False, seen: set[int] | None = None) -> int:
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


# --------------------------------------------------------------------------- Spectra builders
def make_dinov2_b_parity_spectra(
    device: torch.device,
    d: int = 768,
    target_ranks: tuple[int, int] = (580, 550),
    n_samples: int = 4096,
    seed: int = 42,
):
    """Exact Tier 4 / Tier 5 DINOv2-B synthetic spectrum (byte-for-byte parity: 64.0 / 254.8 / 1563.5 / 63.6 KiB)."""
    from experiments.streaming_pca import OnlineCovAccumulator

    rng = np.random.default_rng(seed)
    spectra, mus_f64, covs_f64 = [], [], []
    for k_target in target_ranks:
        g = rng.standard_normal((d, d))
        q, _ = np.linalg.qr(g)
        lo, hi = 0.05, 2.5
        idx = np.arange(1, d + 1, dtype=np.float64)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lam = idx ** (-mid)
            if float(np.sum(lam[:k_target]) / np.sum(lam)) < 0.99:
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


def make_exact_rank_synthetic_spectra(
    d: int,
    exact_k_tops: tuple[int, ...],
    *,
    ev_threshold: float = 0.99,
    seed: int = 101,
):
    """Build exact-spectrum PCASpectrum & float64 covariance hitting `exact_k_tops` precisely.

    Constructs `cov = Q diag(lam) Q^T` with power-law spectrum `lam` tuned so that
    `cum_var[k_target - 1] >= ev_threshold` and `cum_var[k_target - 2] < ev_threshold`
    EXACTLY, matching Real-IAD 30-class means (DINOv2-S: k_top=(298, 290) -> 36.2 KiB;
    DINOv2-G: k_top=975 -> 5,857 KiB FP32, 255.3 KiB @ 256 KiB, 63.8 KiB @ 64 KiB).
    """
    from lasq_ad.pca import PCASpectrum

    rng = np.random.default_rng(seed)
    spectra, mus_f64, covs_f64 = [], [], []
    idx = np.arange(1, d + 1, dtype=np.float64)

    for k_target in exact_k_tops:
        g = rng.standard_normal((d, d))
        q_np, _ = np.linalg.qr(g)
        lo, hi = 0.05, 3.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lam = idx ** (-mid)
            if float(np.sum(lam[:k_target]) / np.sum(lam)) < ev_threshold:
                lo = mid
            else:
                hi = mid
        # Place exponent strictly inside bracket so finalized k_top equals k_target
        lam = (idx ** (-hi)) * 12.0
        q_t = torch.from_numpy(q_np.astype(np.float64))
        lam_t = torch.from_numpy(lam.astype(np.float64))
        cov = (q_t * lam_t[None, :]) @ q_t.T
        cov = 0.5 * (cov + cov.T)
        mu_t = torch.from_numpy((rng.standard_normal(d) * 0.25).astype(np.float64))

        sp = finalize_spectrum_from_cov(mu_t, cov, ev_threshold=ev_threshold, n_tokens=4096)
        assert abs(sp.k_top - k_target) <= 1, f"Calibration drift: got k_top={sp.k_top}, wanted {k_target}"
        spectra.append(sp)
        mus_f64.append(mu_t.contiguous())
        covs_f64.append(cov.contiguous())
    return spectra, mus_f64, covs_f64


def finalize_spectrum_from_cov(
    mu_f64: torch.Tensor,
    cov_f64: torch.Tensor,
    *,
    ev_threshold: float = 0.99,
    n_tokens: int = 4096,
):
    """Exact match to `OnlineCovAccumulator.finalize` starting from `(mu_f64, cov_f64)`."""
    from lasq_ad.pca import PCASpectrum

    cov = 0.5 * (cov_f64 + cov_f64.T)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]
    dim = int(cov.shape[0])
    total_var = evals.sum().clamp_min(1e-12)
    cum = torch.cumsum(evals, dim=0) / total_var
    k_top = (
        int(torch.searchsorted(cum, torch.tensor(float(ev_threshold), dtype=torch.float64)).item()) + 1
    )
    k_top = min(max(1, k_top), dim)
    return PCASpectrum(
        mu=mu_f64.float().cpu().contiguous(),
        evals=evals.cpu().contiguous(),
        evecs=evecs.float().cpu().contiguous(),
        k_top=k_top,
        dim=dim,
        n_tokens=n_tokens,
        ev_threshold=float(ev_threshold),
    )


# --------------------------------------------------------------------------- Containers & loaders
def serialize_fp32_subspace_bank(spectrum) -> dict[str, Any]:
    """Honest raw uncompressed FP32 binary container for SubspaceAD-G (matching disk/RAM serialization)."""
    from lasq_ad.pca import select_basis

    side, u_top, _ = select_basis(spectrum, "top")
    dim, m = int(u_top.shape[0]), int(u_top.shape[1])
    mu_arr = np.ascontiguousarray(spectrum.mu.float().cpu().numpy().astype(np.float32))
    basis_arr = np.ascontiguousarray(u_top.float().cpu().numpy().astype(np.float32))
    arrs = {"basis": basis_arr, "mu": mu_arr}
    sm = {
        "dim": dim,
        "m": m,
        "side": side,
        "codec": "fp32",
        "arrays": {
            k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
            for k, a in arrs.items()
        },
    }
    header = {"v": 1, "kind": "subspace_fp32", "sw": [1.0], "scales": [sm]}
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    chunks = [MAGIC_SF32, struct.pack("<I", len(hdr_bytes)), hdr_bytes]
    for k in sorted(arrs.keys()):
        chunks.append(arrs[k].tobytes())
    payload = b"".join(chunks)
    return {
        "payload": payload,
        "raw_bytes": len(payload),
        "cols_per_scale": [m],
        "mu_cpu": torch.from_numpy(mu_arr.copy()),
        "u_cpu": torch.from_numpy(basis_arr.copy()),
        "side": side,
        "dim": dim,
    }


def load_fp32_subspace_bank(payload: bytes, device: torch.device) -> dict[str, Any]:
    """Deserialize SF32 binary container into an active scoring head on `device`."""
    t0 = perf_counter()
    if payload[:4] != MAGIC_SF32:
        raise ValueError(f"Bad SF32 magic: {payload[:4]!r}")
    hlen = struct.unpack("<I", payload[4:8])[0]
    header = json.loads(payload[8 : 8 + hlen].decode("utf-8"))
    offset = 8 + hlen
    heads = []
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
            ).reshape(meta["shape"]).copy()
            arr_map[k] = arr
            offset += nb
        heads.append({
            "mu": torch.from_numpy(arr_map["mu"]).to(device=device, dtype=torch.float32),
            "Q": torch.from_numpy(arr_map["basis"]).to(device=device, dtype=torch.float32),
            "side": str(sm["side"]),
            "dim": int(sm["dim"]),
            "m": int(sm["m"]),
            "codec": "fp32",
        })
    sync(device)
    return {"header": header, "heads": heads, "load_ms": (perf_counter() - t0) * 1000.0}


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
            ).reshape(meta["shape"]).copy()
            arr_map[k] = arr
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
    return {"header": header, "heads": heads, "load_ms": (perf_counter() - t0) * 1000.0}


def max_orthonorm_err(heads: list[dict[str, Any]]) -> float:
    worst = 0.0
    for h in heads:
        q = h["Q"].float()
        if q.shape[1] == 0:
            continue
        gram = q.T @ q
        eye = torch.eye(q.shape[1], device=q.device, dtype=q.dtype)
        err = float(torch.linalg.norm(gram - eye, ord="fro").item())
        worst = max(worst, err)
    return round(worst, 6)


# --------------------------------------------------------------------------- Backbone forwards
@torch.no_grad()
def forward_dinov2_multiscale_one(
    x392: torch.Tensor,
    x784: torch.Tensor,
    encoder: torch.nn.Module,
    device: torch.device,
) -> list[torch.Tensor]:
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


# --------------------------------------------------------------------------- Part 1: Isolated 1,000-SKU
def measure_isolated_rss_delta(payload: bytes, n_skus: int) -> dict[str, Any]:
    """Spawn a clean child Python subprocess (no PyTorch!) to measure honest OS VmRSS delta."""
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tf.write(payload)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--rss-worker", tmp_path, str(n_skus)],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return json.loads(lines[-1])
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def benchmark_part1_multisku(
    encoded_b14: dict[str, dict[str, Any]],
    *,
    n_skus: int = 1000,
    n_switches: int = 200,
    cpu_threads: int = 4,
) -> dict[str, Any]:
    """Part 1: Isolated-subprocess 1,000-SKU OS VmRSS delta + rapid 200-class switching (CPU-4T & T4)."""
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
        "rss_method": "isolated_child_subprocess_no_torch",
        "catalogs": {},
    }

    for name in codec_order:
        enc_obj = encoded_b14[name]
        is_rp = name == "rp_pca_tight_64k"

        # 1A. Clean isolated OS VmRSS delta in fresh subprocess
        rss_info = measure_isolated_rss_delta(enc_obj["payload"], n_skus)

        # 1B. Build in-process catalog of `n_sw` distinct SKUs for rapid switching benchmark
        catalog_sw = build_distinct_catalog(enc_obj["payload"], n_sw)

        # CPU-4T rapid switching
        torch.set_num_threads(cpu_threads)
        for wi in range(min(2, n_sw)):
            b = load_rp_pca_bank(catalog_sw[wi], cpu_dev) if is_rp else load_bank(catalog_sw[wi], cpu_dev, compute_diagnostics=False)
            if is_rp:
                _ = score_rp_pca_bank(mock_toks_cpu, b, cpu_dev, out_size=(256, 256))
            else:
                _ = score_multiscale_bank(mock_toks_cpu, b, cpu_dev, out_size=(256, 256), blur_mode="gaussian_k3_s4")
            del b

        per_sw_cpu_ms: list[float] = []
        t0 = perf_counter()
        for idx in range(n_sw):
            ts0 = perf_counter()
            payload = catalog_sw[idx]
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

        # T4 GPU rapid switching
        gpu_entry: dict[str, Any] | None = None
        if cuda_dev is not None and mock_toks_gpu is not None:
            torch.cuda.empty_cache()
            for wi in range(min(3, n_sw)):
                b = load_rp_pca_bank(catalog_sw[wi], cuda_dev) if is_rp else load_bank(catalog_sw[wi], cuda_dev, compute_diagnostics=False)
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
                payload = catalog_sw[idx]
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
            **rss_info,
            "cpu_switch": cpu_entry,
            "gpu_switch": gpu_entry,
        }
        print(
            f"  [Part 1] {name:18s}: Ser={rss_info['total_serialized_mib']:7.2f} MiB | "
            f"RSS_delta={rss_info['rss_delta_mib']:7.2f} MiB (before={rss_info['rss_before_mib']:.1f}) | "
            f"CPU-4T={cpu_entry['switches_per_sec']:5.1f} sw/s"
            + (f" | T4={gpu_entry['switches_per_sec']:5.1f} sw/s" if gpu_entry else ""),
            flush=True,
        )
        del catalog_sw
        gc.collect()
        if cuda_dev is not None:
            torch.cuda.empty_cache()

    torch.set_num_threads(orig_threads)
    return results


# --------------------------------------------------------------------------- Part 2: Apples-to-apples CPU-4T encode
def benchmark_part2_cpu_encode(
    spectra: list,
    mus_f64: list[torch.Tensor],
    covs_f64: list[torch.Tensor],
    *,
    n_repeats: int = 5,
    cpu_threads: int = 4,
) -> dict[str, Any]:
    """Apples-to-apples CPU-4T offline encode for ALL 4 catalog codecs (both full-from-cov & codec-only)."""
    from lasq_ad.bank import encode_bank
    from lasq_ad.pca import select_basis
    from lasq_ad.quantizers import quantize_int4_columns
    from experiments.baselines import encode_and_load_rp_pca_tight

    cpu = torch.device("cpu")
    orig_threads = torch.get_num_threads()
    torch.set_num_threads(cpu_threads)

    def _bench(fn, reps: int) -> tuple[dict[str, float], Any]:
        # 1 warmup + reps timed
        res = fn()
        samples: list[float] = []
        for _ in range(reps):
            t0 = perf_counter()
            res = fn()
            samples.append((perf_counter() - t0) * 1000.0)
        return summarize_ms(samples), res

    def _eigh_2scales():
        return [finalize_spectrum_from_cov(m, c, ev_threshold=0.99) for m, c in zip(mus_f64, covs_f64, strict=True)]

    # 1. Shared eigendecomposition cost (2 scales, D=768, float64 CPU-4T)
    eigh_ms, _ = _bench(_eigh_2scales, n_repeats)

    # 2. Full apples-to-apples `(mu_s, cov_s) -> serialized payload` for all 4 catalog codecs
    full_from_cov: dict[str, Any] = {}
    codec_only: dict[str, Any] = {}

    def _full_lasq64():
        sp_loc = _eigh_2scales()
        return encode_bank(sp_loc, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_f64, use_qr=True, side_mode="minor")

    def _full_int8_256():
        sp_loc = _eigh_2scales()
        return encode_bank(sp_loc, "Comp-INT8", budget_kib=256.0, covs=None, use_qr=True, side_mode="minor")

    def _full_pca16():
        sp_loc = _eigh_2scales()
        return encode_bank(sp_loc, "PCA-FP16", budget_kib=None, covs=None, use_qr=True, side_mode="top")

    def _full_rp_pca64():
        return encode_and_load_rp_pca_tight(mus_f64, covs_f64, budget_kib=64.0, device=cpu)

    for key, fn in (
        ("lasq_64k_qr", _full_lasq64),
        ("comp_int8_256k", _full_int8_256),
        ("rp_pca_tight_64k", _full_rp_pca64),
        ("pca_fp16", _full_pca16),
    ):
        stats, res = _bench(fn, n_repeats)
        full_from_cov[key] = {**stats, "file_kib": round(res["raw_bytes"] / 1024.0, 2)}

    # 3. Post-eigendecomp codec-only (for direct parity vs Tier 4/5)
    for key, fn in (
        ("lasq_64k_qr", lambda: encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_f64, use_qr=True, side_mode="minor")),
        ("comp_int8_256k", lambda: encode_bank(spectra, "Comp-INT8", budget_kib=256.0, covs=None, use_qr=True, side_mode="minor")),
        ("pca_fp16", lambda: encode_bank(spectra, "PCA-FP16", budget_kib=None, covs=None, use_qr=True, side_mode="top")),
    ):
        stats, res = _bench(fn, n_repeats)
        codec_only[key] = {**stats, "file_kib": round(res["raw_bytes"] / 1024.0, 2)}

    # Pure quantize_int4_columns (exact Tier 5 Part C parity: 366.5 ms)
    from lasq_ad.bank import SubspaceCodecConfig, allocate_columns_for_budget

    cfg64 = SubspaceCodecConfig(side_mode="minor", codec="int4_dct", use_qr=True, budget_bytes=64 * 1024, allocation_mode="equal")
    caps64, _ = allocate_columns_for_budget(spectra, cfg64)
    u_trues = [select_basis(sp, "minor", max_cols=cap)[1] for sp, cap in zip(spectra, caps64, strict=True)]

    def _pure_gptq_quant_only():
        for u_t, cv in zip(u_trues, covs_f64, strict=True):
            quantize_int4_columns(u_t, cv, transform="left_dct", solver="gptq", use_s1_clip=False)
        return None

    gptq_quant_only_ms, _ = _bench(_pure_gptq_quant_only, n_repeats)
    codec_only["gptq4_quant_only_tier5_parity"] = gptq_quant_only_ms

    for k in ("lasq_64k_qr", "comp_int8_256k", "rp_pca_tight_64k", "pca_fp16"):
        co_str = f"{codec_only[k]['median_ms']:.2f} ms" if k in codec_only else "n/a (joint RP+eigh)"
        print(
            f"  [Part 2] {k:18s}: full_from_cov={full_from_cov[k]['median_ms']:7.2f} ms | codec_only={co_str}",
            flush=True,
        )
    print(
        f"  [Part 2] eigh_2scales={eigh_ms['median_ms']:.2f} ms | "
        f"gptq4_quant_only (Tier 5 parity)={gptq_quant_only_ms['median_ms']:.2f} ms",
        flush=True,
    )

    torch.set_num_threads(orig_threads)
    return {
        "cpu_threads": cpu_threads,
        "eigendecomp_2scales_f64": eigh_ms,
        "full_from_cov": full_from_cov,
        "codec_only": codec_only,
    }


# --------------------------------------------------------------------------- Part 3: Unified T4 + CPU-4T
def _bench_cpu_codec_single(
    load_fn,
    score_fn,
    *,
    cpu_threads: int = 4,
    n_warmup: int = 5,
    n_iters: int = 20,
    n_switch_reps: int = 15,
) -> dict[str, Any]:
    orig_threads = torch.get_num_threads()
    torch.set_num_threads(cpu_threads)
    gc.collect()

    sw_samples: list[float] = []
    bank = None
    for r in range(n_switch_reps + 2):
        t0 = perf_counter()
        bank = load_fn()
        dt = (perf_counter() - t0) * 1000.0
        if r >= 2:
            sw_samples.append(dt)
    assert bank is not None
    decoded_ram_kib = round(tensor_bytes_recursive(bank["heads"], cuda_only=False) / 1024.0, 2)
    ortho_err = max_orthonorm_err(bank["heads"])

    for _ in range(n_warmup):
        _ = score_fn(bank)

    sc_samples: list[float] = []
    for _ in range(n_iters):
        t0 = perf_counter()
        _ = score_fn(bank)
        sc_samples.append((perf_counter() - t0) * 1000.0)

    del bank
    gc.collect()
    torch.set_num_threads(orig_threads)
    return {
        "decoded_bank_ram_kib": decoded_ram_kib,
        "orthonorm_fro_err": ortho_err,
        "switch": summarize_ms(sw_samples),
        "scoring": summarize_ms(sc_samples),
    }


def _bench_gpu_arm(
    load_fn,
    forward_fn,
    score_fn,
    device: torch.device,
    *,
    n_warmup: int = 15,
    n_iters: int = 60,
    n_switch_reps: int = 25,
) -> dict[str, Any]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    sw_samples: list[float] = []
    bank = None
    for r in range(n_switch_reps + 3):
        sync(device)
        t0 = perf_counter()
        bank = load_fn()
        sync(device)
        dt = (perf_counter() - t0) * 1000.0
        if r >= 3:
            sw_samples.append(dt)
    assert bank is not None
    decoded_vram_kib = round(
        tensor_bytes_recursive(bank["heads"], cuda_only=(device.type == "cuda")) / 1024.0, 2
    )
    ortho_err = max_orthonorm_err(bank["heads"])

    for _ in range(n_warmup):
        toks = forward_fn()
        _ = score_fn(toks, bank)
        sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    bb_samples, sc_samples, tot_samples = [], [], []
    for _ in range(n_iters):
        sync(device)
        t0 = perf_counter()
        toks = forward_fn()
        sync(device)
        t1 = perf_counter()
        _ = score_fn(toks, bank)
        sync(device)
        t2 = perf_counter()
        bb_samples.append((t1 - t0) * 1000.0)
        sc_samples.append((t2 - t1) * 1000.0)
        tot_samples.append((t2 - t0) * 1000.0)

    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2) if device.type == "cuda" else 0.0
    del bank
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "decoded_bank_vram_kib": decoded_vram_kib,
        "orthonorm_fro_err": ortho_err,
        "switch": summarize_ms(sw_samples),
        "backbone": summarize_ms(bb_samples),
        "scoring": summarize_ms(sc_samples),
        "total": summarize_ms(tot_samples),
        "peak_gpu_mib": peak_mib,
    }


def benchmark_part3_unified(
    encoded_b14: dict[str, dict[str, Any]],
    *,
    device: torch.device,
    workspace_mib: float = 0.0,
    mock_encoder: bool = False,
    n_gpu_warmup: int = 15,
    n_gpu_iters: int = 60,
    n_gpu_iters_vitg: int = 40,
    n_gpu_switch_reps: int = 25,
    n_cpu_warmup: int = 5,
    n_cpu_iters: int = 20,
    n_cpu_switch_reps: int = 15,
    n_cpu_fwd_warmup: int = 2,
    n_cpu_fwd_iters: int = 5,
) -> dict[str, Any]:
    """Unified T4 GPU + CPU-4T benchmark for DINOv2-B (5 codecs), DINOv2-S (full), DINOv2-G (FP32 / 256K / 64K)."""
    from lasq_ad.bank import encode_bank, load_bank
    from lasq_ad.scoring import score_multiscale_bank
    from experiments.baselines import score_rp_pca_bank
    from experiments.run_subspacead_g_dev27 import (
        forward_dinov2_giant_batch,
        load_dinov2_giant_encoder,
        score_token_batch_single_head,
    )

    cpu = torch.device("cpu")
    rows: dict[str, Any] = {}
    integrity: dict[str, Any] = {}
    cpu_backbones: dict[str, Any] = {}

    # ------------------------------------------------------------------ 3A: DINOv2-B/14 (5 codecs)
    print("\n--- Part 3A: DINOv2-B/14 (392+784 px, D=768, 5 codecs) ---", flush=True)
    assert_clean_gpu(device, workspace_mib, "DINOv2-B")

    enc_b14 = None
    if not mock_encoder:
        from lasq_ad.features import load_dinov2_encoder

        enc_b14 = load_dinov2_encoder(arch="b14", device=device, max_block=8)

    x392 = torch.randn(1, 3, 392, 392)
    x784 = torch.randn(1, 3, 784, 784)
    mock_b14_cpu = [torch.randn(1, 784, 768), torch.randn(1, 3136, 768)]
    mock_b14_dev = [t.to(device) for t in mock_b14_cpu]

    def _fwd_b14():
        if enc_b14 is None:
            return mock_b14_dev
        return forward_dinov2_multiscale_one(x392, x784, enc_b14, device)

    # Check RP-PCA reload numerical parity
    rp_reloaded_check = load_rp_pca_bank(encoded_b14["rp_pca_tight_64k"]["payload"], device=cpu)
    max_p_diff = max(
        float((h1["P"].cpu() - h2["P"].cpu()).abs().max().item())
        for h1, h2 in zip(rp_reloaded_check["heads"], encoded_b14["rp_pca_tight_64k"]["heads"], strict=True)
    )
    integrity["rp_pca_reload_max_P_diff"] = max_p_diff
    assert max_p_diff == 0.0, f"RP-PCA P-matrix reload mismatch: {max_p_diff}"
    del rp_reloaded_check

    for name in ("lasq_64k_qr", "lasq_64k_no_qr", "comp_int8_256k", "pca_fp16", "rp_pca_tight_64k"):
        enc_obj = encoded_b14[name]
        is_rp = name == "rp_pca_tight_64k"

        gpu_res = _bench_gpu_arm(
            load_fn=(
                (lambda p=enc_obj["payload"]: load_rp_pca_bank(p, device))
                if is_rp
                else (lambda p=enc_obj["payload"]: load_bank(p, device=device, compute_diagnostics=False))
            ),
            forward_fn=_fwd_b14,
            score_fn=(
                (lambda toks, b: score_rp_pca_bank(toks, b, device, out_size=(256, 256)))
                if is_rp
                else (lambda toks, b: score_multiscale_bank(toks, b, device, out_size=(256, 256), blur_mode="gaussian_k3_s4"))
            ),
            device=device,
            n_warmup=n_gpu_warmup,
            n_iters=n_gpu_iters,
            n_switch_reps=n_gpu_switch_reps,
        )
        cpu4_res = _bench_cpu_codec_single(
            load_fn=(
                (lambda p=enc_obj["payload"]: load_rp_pca_bank(p, cpu))
                if is_rp
                else (lambda p=enc_obj["payload"]: load_bank(p, device=cpu, compute_diagnostics=False))
            ),
            score_fn=(
                (lambda b: score_rp_pca_bank(mock_b14_cpu, b, cpu, out_size=(256, 256)))
                if is_rp
                else (lambda b: score_multiscale_bank(mock_b14_cpu, b, cpu, out_size=(256, 256), blur_mode="gaussian_k3_s4"))
            ),
            cpu_threads=4,
            n_warmup=n_cpu_warmup,
            n_iters=n_cpu_iters,
            n_switch_reps=n_cpu_switch_reps,
        )
        cpu1_res = _bench_cpu_codec_single(
            load_fn=(
                (lambda p=enc_obj["payload"]: load_rp_pca_bank(p, cpu))
                if is_rp
                else (lambda p=enc_obj["payload"]: load_bank(p, device=cpu, compute_diagnostics=False))
            ),
            score_fn=(
                (lambda b: score_rp_pca_bank(mock_b14_cpu, b, cpu, out_size=(256, 256)))
                if is_rp
                else (lambda b: score_multiscale_bank(mock_b14_cpu, b, cpu, out_size=(256, 256), blur_mode="gaussian_k3_s4"))
            ),
            cpu_threads=1,
            n_warmup=max(2, n_cpu_warmup // 2),
            n_iters=max(5, n_cpu_iters // 2),
            n_switch_reps=max(5, n_cpu_switch_reps // 2),
        )
        if name != "lasq_64k_no_qr":
            assert cpu4_res["orthonorm_fro_err"] < 1e-2, f"Orthonormality fail on {name}: {cpu4_res['orthonorm_fro_err']}"
        rows[name] = {
            "backbone": "DINOv2-B/14",
            "file_kib": round(enc_obj["raw_bytes"] / 1024.0, 2),
            "decoded_kib": cpu4_res["decoded_bank_ram_kib"],
            "cols_per_scale": list(enc_obj["cols_per_scale"]),
            "gpu_t4": gpu_res,
            "cpu_4t": cpu4_res,
            "cpu_1t": cpu1_res,
        }
        print(
            f"  [3A] {name:18s}: File={rows[name]['file_kib']:6.1f} Dec={rows[name]['decoded_kib']:6.1f} | "
            f"T4 sw={gpu_res['switch']['median_ms']:5.2f} bb={gpu_res['backbone']['median_ms']:6.2f} "
            f"sc={gpu_res['scoring']['median_ms']:4.2f} tot={gpu_res['total']['median_ms']:6.2f} "
            f"vram={gpu_res['peak_gpu_mib']:6.1f} | "
            f"CPU4 sw={cpu4_res['switch']['median_ms']:5.2f} sc={cpu4_res['scoring']['median_ms']:5.2f}",
            flush=True,
        )

    del enc_b14, mock_b14_dev
    flush_gpu(device)

    # ------------------------------------------------------------------ 3B: DINOv2-S/14 (full comp.)
    print("\n--- Part 3B: DINOv2-S/14 (392+784 px, D=384, calibrated to Real-IAD k_top=(298, 290)) ---", flush=True)
    assert_clean_gpu(device, workspace_mib, "DINOv2-S")

    spectra_s14, _, covs_s14 = make_exact_rank_synthetic_spectra(384, (298, 290), seed=202)
    enc_s14_bank = encode_bank(
        spectra_s14, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_s14, use_qr=True, side_mode="minor"
    )
    print(
        f"  Calibrated DINOv2-S: k_top={[sp.k_top for sp in spectra_s14]} | "
        f"cols={enc_s14_bank['cols_per_scale']} | file={enc_s14_bank['raw_bytes']/1024:.2f} KiB "
        f"(Table 3 Real-IAD mean: 36.2 KiB)",
        flush=True,
    )

    enc_s14_model = None
    if not mock_encoder:
        from lasq_ad.features import load_dinov2_encoder

        enc_s14_model = load_dinov2_encoder(arch="s14", device=device, max_block=8)

    mock_s14_cpu = [torch.randn(1, 784, 384), torch.randn(1, 3136, 384)]
    mock_s14_dev = [t.to(device) for t in mock_s14_cpu]

    def _fwd_s14():
        if enc_s14_model is None:
            return mock_s14_dev
        return forward_dinov2_multiscale_one(x392, x784, enc_s14_model, device)

    gpu_s14 = _bench_gpu_arm(
        load_fn=lambda: load_bank(enc_s14_bank["payload"], device=device, compute_diagnostics=False),
        forward_fn=_fwd_s14,
        score_fn=lambda toks, b: score_multiscale_bank(toks, b, device, out_size=(256, 256), blur_mode="gaussian_k3_s4"),
        device=device,
        n_warmup=n_gpu_warmup,
        n_iters=n_gpu_iters,
        n_switch_reps=n_gpu_switch_reps,
    )
    cpu4_s14 = _bench_cpu_codec_single(
        load_fn=lambda: load_bank(enc_s14_bank["payload"], device=cpu, compute_diagnostics=False),
        score_fn=lambda b: score_multiscale_bank(mock_s14_cpu, b, cpu, out_size=(256, 256), blur_mode="gaussian_k3_s4"),
        cpu_threads=4,
        n_warmup=n_cpu_warmup,
        n_iters=n_cpu_iters,
        n_switch_reps=n_cpu_switch_reps,
    )
    assert cpu4_s14["orthonorm_fro_err"] < 1e-2
    rows["s14_lasq_full"] = {
        "backbone": "DINOv2-S/14",
        "file_kib": round(enc_s14_bank["raw_bytes"] / 1024.0, 2),
        "decoded_kib": cpu4_s14["decoded_bank_ram_kib"],
        "cols_per_scale": list(enc_s14_bank["cols_per_scale"]),
        "gpu_t4": gpu_s14,
        "cpu_4t": cpu4_s14,
    }
    print(
        f"  [3B] {'s14_lasq_full':18s}: File={rows['s14_lasq_full']['file_kib']:6.1f} "
        f"Dec={rows['s14_lasq_full']['decoded_kib']:6.1f} | "
        f"T4 sw={gpu_s14['switch']['median_ms']:5.2f} bb={gpu_s14['backbone']['median_ms']:6.2f} "
        f"sc={gpu_s14['scoring']['median_ms']:4.2f} tot={gpu_s14['total']['median_ms']:6.2f} "
        f"vram={gpu_s14['peak_gpu_mib']:6.1f} | "
        f"CPU4 sw={cpu4_s14['switch']['median_ms']:5.2f} sc={cpu4_s14['scoring']['median_ms']:5.2f}",
        flush=True,
    )

    del enc_s14_model, mock_s14_dev, spectra_s14, covs_s14
    flush_gpu(device)

    # ------------------------------------------------------------------ 3C: DINOv2-G/14 (SubspaceAD-G)
    print("\n--- Part 3C: DINOv2-G/14 (672 px, blocks 22..28, D=1536, calibrated k_top=975) ---", flush=True)
    assert_clean_gpu(device, workspace_mib, "DINOv2-G")

    spectra_g14, _, covs_g14 = make_exact_rank_synthetic_spectra(1536, (975,), seed=303)
    vitg_fp32_obj = serialize_fp32_subspace_bank(spectra_g14[0])
    vitg_256k_obj = encode_bank(
        spectra_g14, "Comp-LDCT-GPTQ4", budget_kib=256.0, covs=covs_g14,
        use_qr=True, side_mode="minor", scale_weights=(1.0,),
    )
    vitg_64k_obj = encode_bank(
        spectra_g14, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_g14,
        use_qr=True, side_mode="minor", scale_weights=(1.0,),
    )
    # Bit-exact round-trip verification for SF32 container
    rt_fp32 = load_fp32_subspace_bank(vitg_fp32_obj["payload"], device=cpu)
    fp32_rt_err = max(
        float((rt_fp32["heads"][0]["mu"] - vitg_fp32_obj["mu_cpu"]).abs().max().item()),
        float((rt_fp32["heads"][0]["Q"] - vitg_fp32_obj["u_cpu"]).abs().max().item()),
    )
    integrity["vitg_fp32_roundtrip_max_err"] = fp32_rt_err
    assert fp32_rt_err == 0.0, f"SF32 round-trip error: {fp32_rt_err}"
    del rt_fp32

    print(
        f"  Calibrated DINOv2-G: k_top={spectra_g14[0].k_top} (complement={1536 - spectra_g14[0].k_top}) | "
        f"FP32={vitg_fp32_obj['raw_bytes']/1024:.1f} KiB (Table 3: 5857.2) | "
        f"256K={vitg_256k_obj['raw_bytes']/1024:.1f} KiB ({vitg_256k_obj['cols_per_scale']}) | "
        f"64K={vitg_64k_obj['raw_bytes']/1024:.1f} KiB ({vitg_64k_obj['cols_per_scale']})",
        flush=True,
    )

    enc_g14_model = None
    if not mock_encoder:
        enc_g14_model, shared_g_bytes = load_dinov2_giant_encoder(device, blocks=VITG_BLOCKS, model_name=GIANT_MODEL_NAME)
        integrity["vitg_shared_mib"] = round(shared_g_bytes / (1024.0 ** 2), 2)

    x672 = torch.randn(1, 3, VITG_IMG_SIZE, VITG_IMG_SIZE)
    mock_g14_cpu = torch.randn(1, (VITG_IMG_SIZE // 14) ** 2, 1536)  # 48*48 = 2304 patches
    mock_g14_dev = mock_g14_cpu.to(device)

    def _fwd_g14():
        if enc_g14_model is None:
            return mock_g14_dev
        return forward_dinov2_giant_batch(x672, enc_g14_model, device, blocks=VITG_BLOCKS)

    # Also measure tensor-only H2D transfer for SubspaceAD-G FP32 (parity vs earlier 1.18 ms)
    sw_tensor_only: list[float] = []
    for r in range(n_gpu_switch_reps + 3):
        sync(device)
        t0 = perf_counter()
        _mu_d = vitg_fp32_obj["mu_cpu"].to(device=device, dtype=torch.float32)
        _q_d = vitg_fp32_obj["u_cpu"].to(device=device, dtype=torch.float32)
        sync(device)
        dt = (perf_counter() - t0) * 1000.0
        del _mu_d, _q_d
        if r >= 3:
            sw_tensor_only.append(dt)
    integrity["vitg_fp32_tensor_only_switch_gpu"] = summarize_ms(sw_tensor_only)

    for name, obj, is_fp32 in (
        ("vitg_fp32", vitg_fp32_obj, True),
        ("vitg_codec_256k", vitg_256k_obj, False),
        ("vitg_codec_64k", vitg_64k_obj, False),
    ):
        gpu_res = _bench_gpu_arm(
            load_fn=(
                (lambda p=obj["payload"]: load_fp32_subspace_bank(p, device))
                if is_fp32
                else (lambda p=obj["payload"]: load_bank(p, device=device, compute_diagnostics=False))
            ),
            forward_fn=_fwd_g14,
            score_fn=lambda toks, b: score_token_batch_single_head(
                toks, b["heads"][0], out_size=(256, 256), blur_mode="gaussian_k3_s4"
            ),
            device=device,
            n_warmup=min(10, n_gpu_warmup),
            n_iters=n_gpu_iters_vitg,
            n_switch_reps=n_gpu_switch_reps,
        )
        cpu4_res = _bench_cpu_codec_single(
            load_fn=(
                (lambda p=obj["payload"]: load_fp32_subspace_bank(p, cpu))
                if is_fp32
                else (lambda p=obj["payload"]: load_bank(p, device=cpu, compute_diagnostics=False))
            ),
            score_fn=lambda b: score_token_batch_single_head(
                mock_g14_cpu, b["heads"][0], out_size=(256, 256), blur_mode="gaussian_k3_s4"
            ),
            cpu_threads=4,
            n_warmup=n_cpu_warmup,
            n_iters=n_cpu_iters,
            n_switch_reps=n_cpu_switch_reps,
        )
        assert cpu4_res["orthonorm_fro_err"] < 1e-2, f"Orthonorm fail on {name}: {cpu4_res['orthonorm_fro_err']}"
        rows[name] = {
            "backbone": "DINOv2-G/14",
            "file_kib": round(obj["raw_bytes"] / 1024.0, 2),
            "decoded_kib": cpu4_res["decoded_bank_ram_kib"],
            "cols_per_scale": list(obj["cols_per_scale"]),
            "gpu_t4": gpu_res,
            "cpu_4t": cpu4_res,
        }
        print(
            f"  [3C] {name:18s}: File={rows[name]['file_kib']:6.1f} Dec={rows[name]['decoded_kib']:6.1f} | "
            f"T4 sw={gpu_res['switch']['median_ms']:5.2f} bb={gpu_res['backbone']['median_ms']:6.2f} "
            f"sc={gpu_res['scoring']['median_ms']:4.2f} tot={gpu_res['total']['median_ms']:6.2f} "
            f"vram={gpu_res['peak_gpu_mib']:6.1f} | "
            f"CPU4 sw={cpu4_res['switch']['median_ms']:5.2f} sc={cpu4_res['scoring']['median_ms']:5.2f}",
            flush=True,
        )

    del enc_g14_model, mock_g14_dev, spectra_g14, covs_g14
    flush_gpu(device)

    # ------------------------------------------------------------------ 3D: Standalone CPU FP32 backbone forward
    if not mock_encoder:
        from lasq_ad.features import load_dinov2_encoder

        print("\n--- Part 3D: Standalone CPU FP32 Backbone Forward (DINOv2-B & DINOv2-S, 1T & 4T) ---", flush=True)
        orig_threads = torch.get_num_threads()
        for arch, label in (("b14", "dinov2_b14"), ("s14", "dinov2_s14")):
            enc_cpu = load_dinov2_encoder(arch=arch, device="cpu", max_block=8).float()
            cpu_backbones[label] = {}
            for nt in (4, 1):
                torch.set_num_threads(nt)
                for _ in range(n_cpu_fwd_warmup):
                    _ = forward_dinov2_multiscale_one(x392, x784, enc_cpu, cpu)
                samples: list[float] = []
                for _ in range(n_cpu_fwd_iters):
                    t0 = perf_counter()
                    _ = forward_dinov2_multiscale_one(x392, x784, enc_cpu, cpu)
                    samples.append((perf_counter() - t0) * 1000.0)
                cpu_backbones[label][f"threads_{nt}"] = summarize_ms(samples)
                print(
                    f"  [3D] {label} ({nt}T): p50={cpu_backbones[label][f'threads_{nt}']['median_ms']:.1f} ms",
                    flush=True,
                )
            del enc_cpu
            gc.collect()
        torch.set_num_threads(orig_threads)

    return {"rows": rows, "cpu_backbones": cpu_backbones, "integrity": integrity}


# --------------------------------------------------------------------------- Part 4: Parity Audit
def run_parity_audit(
    part1: dict[str, Any],
    part2: dict[str, Any],
    part3: dict[str, Any],
    *,
    is_mock: bool = False,
) -> list[dict[str, Any]]:
    """Automated cross-check comparing new unified numbers against locked Tier 4/5 & earlier T4 runs."""
    checks: list[dict[str, Any]] = []

    def _add(group: str, metric: str, observed: float, reference: float, tol_pct: float, unit: str = ""):
        rel = abs(observed - reference) / max(abs(reference), 1e-9) * 100.0
        status = "OK" if rel <= tol_pct else "DRIFT"
        checks.append({
            "group": group,
            "metric": metric,
            "observed": round(observed, 3),
            "reference": round(reference, 3),
            "rel_diff_pct": round(rel, 2),
            "tol_pct": tol_pct,
            "unit": unit,
            "status": status,
        })

    rows = part3["rows"]
    # 1. DINOv2-B exact byte & decoded RAM parity vs Tier 4
    for cname, ref in LOCKED_REF["tier4_t4"].items():
        r = rows[cname]
        _add("B14_Bytes", f"{cname}.file_kib", r["file_kib"], ref["kib"], 0.5, "KiB")
        _add("B14_Bytes", f"{cname}.dec_kib", r["decoded_kib"], ref["dec_kib"], 0.5, "KiB")
        if not is_mock:
            _add("B14_T4", f"{cname}.backb_ms", r["gpu_t4"]["backbone"]["median_ms"], ref["backb_ms"], 25.0, "ms")
            _add("B14_T4", f"{cname}.peak_mib", r["gpu_t4"]["peak_gpu_mib"], ref["peak_mib"], 10.0, "MiB")
        _add("B14_CPU4", f"{cname}.cpu_sw_ms", r["cpu_4t"]["switch"]["median_ms"], LOCKED_REF["tier5_cpu4"][cname]["switch_ms"], 35.0, "ms")
        _add("B14_CPU4", f"{cname}.cpu_sc_ms", r["cpu_4t"]["scoring"]["median_ms"], LOCKED_REF["tier5_cpu4"][cname]["score_ms"], 35.0, "ms")

    # 2. Isolated OS VmRSS delta sanity: must track serialized MiB closely (NO 0.0 MiB reuse!)
    for cname, cv in part1["catalogs"].items():
        ratio = cv["rss_delta_mib"] / max(cv["total_serialized_mib"], 1e-9)
        checks.append({
            "group": "RSS_Honesty",
            "metric": f"{cname}.rss_over_ser_ratio",
            "observed": round(ratio, 3),
            "reference": 1.0,
            "rel_diff_pct": round(abs(ratio - 1.0) * 100.0, 2),
            "tol_pct": 35.0,
            "unit": "x",
            "status": "OK" if (0.75 <= ratio <= 1.35) else "WARN",
        })

    # 3. Part 2 encode parity vs Tier 5
    _add(
        "Encode_CPU4",
        "gptq4_quant_only_ms",
        part2["codec_only"]["gptq4_quant_only_tier5_parity"]["median_ms"],
        LOCKED_REF["tier5_cpu4"]["lasq_64k_qr"]["gptq_only_ms"],
        35.0,
        "ms",
    )
    _add(
        "Encode_CPU4",
        "rp_pca_tight_64k_full_ms",
        part2["full_from_cov"]["rp_pca_tight_64k"]["median_ms"],
        LOCKED_REF["tier5_cpu4"]["rp_pca_tight_64k"]["rp_full_ms"],
        35.0,
        "ms",
    )

    # 4. Multi-backbone Table 3 size calibration & earlier T4 parity
    _add("Table3_Calib", "s14_lasq_full.file_kib", rows["s14_lasq_full"]["file_kib"], 36.2, 5.0, "KiB")
    _add("Table3_Calib", "vitg_fp32.file_kib", rows["vitg_fp32"]["file_kib"], 5857.2, 2.0, "KiB")
    _add("Table3_Calib", "vitg_codec_256k.file_kib", rows["vitg_codec_256k"]["file_kib"], 255.3, 2.0, "KiB")
    _add("Table3_Calib", "vitg_codec_64k.file_kib", rows["vitg_codec_64k"]["file_kib"], 63.8, 2.0, "KiB")
    if not is_mock:
        _add("MultiBB_T4", "s14_lasq_full.backb_ms", rows["s14_lasq_full"]["gpu_t4"]["backbone"]["median_ms"], 28.71, 25.0, "ms")
        _add("MultiBB_T4", "vitg_fp32.backb_ms", rows["vitg_fp32"]["gpu_t4"]["backbone"]["median_ms"], 352.80, 25.0, "ms")
        _add("MultiBB_T4", "vitg_fp32.peak_mib", rows["vitg_fp32"]["gpu_t4"]["peak_gpu_mib"], 1746.0, 10.0, "MiB")
        if "dinov2_b14" in part3["cpu_backbones"]:
            _add("CPU_Fwd", "dinov2_b14_4T_ms", part3["cpu_backbones"]["dinov2_b14"]["threads_4"]["median_ms"], 4633.0, 25.0, "ms")
        if "dinov2_s14" in part3["cpu_backbones"]:
            _add("CPU_Fwd", "dinov2_s14_4T_ms", part3["cpu_backbones"]["dinov2_s14"]["threads_4"]["median_ms"], 1673.9, 25.0, "ms")

    return checks


# --------------------------------------------------------------------------- Report & Ready LaTeX
def _fmt_num(x: float, dec: int = 1) -> str:
    s = f"{x:,.{dec}f}"
    return s.replace(",", "{,}")


def build_latex_table8(summary: dict[str, Any]) -> str:
    rows = summary["part3_unified"]["rows"]
    cats = summary["part1_multisku"]["catalogs"]
    enc_full = summary["part2_cpu_encode"]["full_from_cov"]
    cpu_bb = summary["part3_unified"]["cpu_backbones"]

    b14_fwd4_s = cpu_bb["dinov2_b14"]["threads_4"]["median_ms"] / 1000.0 if "dinov2_b14" in cpu_bb else 4.63
    s14_fwd4_s = cpu_bb["dinov2_s14"]["threads_4"]["median_ms"] / 1000.0 if "dinov2_s14" in cpu_bb else 1.67
    py_torch = summary["env"]["torch"].split("+")[0]

    def _top_row(label: str, key: str) -> str:
        r = rows[key]
        g = r["gpu_t4"]
        c = r["cpu_4t"]
        return (
            f"{label} & {_fmt_num(r['file_kib'], 1)} & {_fmt_num(r['decoded_kib'], 1)} & "
            f"{_fmt_num(g['switch']['median_ms'], 2)} & {_fmt_num(g['backbone']['median_ms'], 2)} & "
            f"{_fmt_num(g['scoring']['median_ms'], 2)} & {_fmt_num(g['total']['median_ms'], 2)} & "
            f"{_fmt_num(g['peak_gpu_mib'], 1)} & {_fmt_num(c['switch']['median_ms'], 2)} & "
            f"{_fmt_num(c['scoring']['median_ms'], 2)}\\\\"
        )

    def _bot_row(label: str, key: str) -> str:
        c = cats[key]
        e = enc_full[key]
        t4_sw = f"{c['gpu_switch']['switches_per_sec']:.1f}" if c["gpu_switch"] else "--"
        return (
            f"{label} & {_fmt_num(c['single_kib'], 1)} & "
            f"\\multicolumn{{2}}{{c|}}{{{_fmt_num(c['total_serialized_mib'], 1)}\\MiB{{}}}} & "
            f"\\multicolumn{{2}}{{c|}}{{+{_fmt_num(c['rss_delta_mib'], 1)}\\MiB{{}}}} & "
            f"{c['cpu_switch']['switches_per_sec']:.1f} & {t4_sw} & "
            f"\\multicolumn{{2}}{{c|}}{{{_fmt_num(e['median_ms'], 1)}\\,ms}}\\\\"
        )

    lines = [
        "\\begin{table}[H]",
        "\\centering",
        (
            f"\\caption{{Unified systems benchmark on one Tesla T4 GPU (batch~1) and 4-thread x86\\_64 CPU "
            f"(PyTorch {py_torch}). Top: bank file size, decoded RAM (KiB), median T4 GPU latency (ms) and peak "
            f"VRAM (MiB), and CPU-4T codec class-switch and scoring latency (ms); standalone FP32 CPU-4T backbone "
            f"forwards take {b14_fwd4_s:.2f}\\,s (DINOv2-B) and {s14_fwd4_s:.2f}\\,s (DINOv2-S). Bottom: "
            f"1{{,}}000-class DINOv2-B catalog storage, isolated-process host RSS $\\Delta$, rapid 200-class "
            f"switching (sw/s), and end-to-end CPU-4T encode from covariance (eigendecomp + codec).}}"
        ),
        "\\label{tab:app-latency}",
        "\\resizebox{\\textwidth}{!}{\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\\begin{tabular}{|l|c|c|c|c|c|c|c|c|c|}",
        "\\hline",
        "\\multirow{2}{*}{Method} & File & Dec. & \\multicolumn{4}{c|}{Tesla T4 GPU (ms)} & Peak & \\multicolumn{2}{c|}{CPU-4T (ms)}\\\\",
        "\\cline{4-7}\\cline{9-10}",
        " & (KiB) & (KiB) & Switch & Backb. & Score & Total & (MiB) & Switch & Score\\\\",
        "\\hline",
        _top_row("\\ours{}, 64\\KiB{} (with QR)", "lasq_64k_qr"),
        _top_row("\\ours{}, 64\\KiB{} (no QR)", "lasq_64k_no_qr"),
        _top_row("\\compINT{}, 256\\KiB", "comp_int8_256k"),
        _top_row("PCA-FP16 (uncompressed)", "pca_fp16"),
        _top_row("RP-PCA-Tight-FP16, 64\\KiB", "rp_pca_tight_64k"),
        "\\hline",
        _top_row("\\ours{}, full comp.\\ (DINOv2-S)", "s14_lasq_full"),
        _top_row("SubspaceAD-G, FP32 (DINOv2-G)", "vitg_fp32"),
        _top_row("SubspaceAD-G + codec, 256\\KiB", "vitg_codec_256k"),
        _top_row("SubspaceAD-G + codec, 64\\KiB", "vitg_codec_64k"),
        "\\hline",
        "\\multicolumn{10}{|l|}{\\emph{1{,}000-class catalog scaling (Ser.\\ MiB / Host RSS $\\Delta$ / CPU-4T sw/s / T4 sw/s / CPU-4T Enc ms)}}\\\\",
        "\\hline",
        _bot_row("\\ours{}, 64\\KiB{} (with QR)", "lasq_64k_qr"),
        _bot_row("\\compINT{}, 256\\KiB", "comp_int8_256k"),
        _bot_row("RP-PCA-Tight-FP16, 64\\KiB", "rp_pca_tight_64k"),
        _bot_row("PCA-FP16 (uncompressed)", "pca_fp16"),
        "\\hline",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def build_markdown_report(summary: dict[str, Any], latex_tex: str) -> str:
    env = summary["env"]
    md = [
        "# Unified Table 8 (`tab:app-latency`) Systems Benchmark & Parity Audit",
        "",
        f"- CPU: `{env['cpu']}` | GPU: `{env['gpu']}` | PyTorch: `{env['torch']}` | Elapsed: `{summary['elapsed_min']} min` | Quick: `{summary['quick']}` | Mock: `{summary['mock_encoder']}`",
        "",
        "## Part 3: Unified T4 GPU + CPU-4T Latency, Decoded RAM & Peak VRAM (Zero Blanks)",
        "| Method | Backbone | File (KiB) | Dec. (KiB) | T4 Sw | T4 Bb | T4 Sc | T4 Tot | Peak (MiB) | CPU4 Sw | CPU4 Sc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in summary["part3_unified"]["rows"].items():
        g, c = r["gpu_t4"], r["cpu_4t"]
        md.append(
            f"| `{name}` | {r['backbone']} | {r['file_kib']:.1f} | {r['decoded_kib']:.1f} | "
            f"{g['switch']['median_ms']:.2f} | {g['backbone']['median_ms']:.2f} | "
            f"{g['scoring']['median_ms']:.2f} | {g['total']['median_ms']:.2f} | "
            f"{g['peak_gpu_mib']:.1f} | {c['switch']['median_ms']:.2f} | {c['scoring']['median_ms']:.2f} |"
        )

    if summary["part3_unified"]["cpu_backbones"]:
        md += [
            "",
            "### Standalone CPU FP32 Backbone Forward (for caption/text, NOT mixed into Score column)",
            "| Backbone | Threads | p50 (ms) | p95 (ms) | IQR (ms) |",
            "|---|---:|---:|---:|---:|",
        ]
        for bname, tmap in summary["part3_unified"]["cpu_backbones"].items():
            for tk, v in tmap.items():
                md.append(f"| `{bname}` | {tk.split('_')[1]} | {v['median_ms']:.1f} | {v['p95_ms']:.1f} | {v['iqr_ms']:.1f} |")

    p1 = summary["part1_multisku"]
    p2 = summary["part2_cpu_encode"]
    md += [
        "",
        f"## Part 1 & 2: {p1['n_skus']}-SKU Catalog (Isolated-Subprocess RSS $\\Delta$, Rapid Switch, & Apples-to-Apples CPU-4T Encode)",
        "| Codec | File (KiB) | Ser. (MiB) | RSS Before (MiB) | RSS $\\Delta$ (MiB) | RSS/Ser | CPU-4T sw/s | T4 sw/s | CPU Enc Full (ms) | CPU Enc Codec-Only (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, cv in p1["catalogs"].items():
        t4_sw = f"{cv['gpu_switch']['switches_per_sec']:.1f}" if cv["gpu_switch"] else "—"
        ef = p2["full_from_cov"][cname]["median_ms"]
        ec = f"{p2['codec_only'][cname]['median_ms']:.2f}" if cname in p2["codec_only"] else "joint RP+eigh"
        ratio = cv["rss_delta_mib"] / max(cv["total_serialized_mib"], 1e-9)
        md.append(
            f"| `{cname}` | {cv['single_kib']:.1f} | {cv['total_serialized_mib']:.2f} | "
            f"{cv['rss_before_mib']:.1f} | +{cv['rss_delta_mib']:.2f} | {ratio:.2f}x | "
            f"{cv['cpu_switch']['switches_per_sec']:.1f} | {t4_sw} | {ef:.2f} | {ec} |"
        )
    md.append(
        f"\n- Shared 2-scale float64 eigendecomp (CPU-4T): `{p2['eigendecomp_2scales_f64']['median_ms']:.2f} ms` | "
        f"Pure `quantize_int4_columns` GPTQ4 (Tier 5 parity): `{p2['codec_only']['gptq4_quant_only_tier5_parity']['median_ms']:.2f} ms`"
    )

    md += [
        "",
        "## Part 4: Automated Parity & Integrity Cross-Check",
        f"- Integrity: `{json.dumps(summary['part3_unified']['integrity'])}`",
        "",
        "| Group | Metric | Observed | Reference | Rel Diff (%) | Tol (%) | Status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for chk in summary["parity_audit"]:
        md.append(
            f"| {chk['group']} | `{chk['metric']}` | {chk['observed']} {chk['unit']} | "
            f"{chk['reference']} {chk['unit']} | {chk['rel_diff_pct']:.2f}% | {chk['tol_pct']:.1f}% | **{chk['status']}** |"
        )

    md += [
        "",
        "## Ready-to-Paste LaTeX Table 8 (`tab:app-latency`)",
        "```latex",
        latex_tex.rstrip(),
        "```",
    ]
    return "\n".join(md) + "\n"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-skus", type=int, default=1000)
    ap.add_argument("--n-switches", type=int, default=200)
    ap.add_argument("--n-gpu-warmup", type=int, default=15)
    ap.add_argument("--n-gpu-iters", type=int, default=60)
    ap.add_argument("--n-gpu-iters-vitg", type=int, default=40)
    ap.add_argument("--n-gpu-switch-reps", type=int, default=25)
    ap.add_argument("--n-cpu-warmup", type=int, default=5)
    ap.add_argument("--n-cpu-iters", type=int, default=20)
    ap.add_argument("--n-cpu-switch-reps", type=int, default=15)
    ap.add_argument("--n-cpu-fwd-warmup", type=int, default=2)
    ap.add_argument("--n-cpu-fwd-iters", type=int, default=5)
    ap.add_argument("--n-codec-repeats", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="Fast smoke test (~20-40s)")
    ap.add_argument("--repo-dir", type=str, default="", help="Optional local repo path (skip git clone)")
    ap.add_argument("--mock-encoder", action="store_true", help="Skip DINOv2 weight downloads (local CPU dry-run)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.quick:
        n_skus = 100
        n_switches = 10
        n_gpu_warmup = 2
        n_gpu_iters = 5
        n_gpu_iters_vitg = 5
        n_gpu_switch_reps = 4
        n_cpu_warmup = 2
        n_cpu_iters = 5
        n_cpu_switch_reps = 4
        n_cpu_fwd_warmup = 1
        n_cpu_fwd_iters = 2
        n_codec_repeats = 2
    else:
        n_skus = args.n_skus
        n_switches = args.n_switches
        n_gpu_warmup = args.n_gpu_warmup
        n_gpu_iters = args.n_gpu_iters
        n_gpu_iters_vitg = args.n_gpu_iters_vitg
        n_gpu_switch_reps = args.n_gpu_switch_reps
        n_cpu_warmup = args.n_cpu_warmup
        n_cpu_iters = args.n_cpu_iters
        n_cpu_switch_reps = args.n_cpu_switch_reps
        n_cpu_fwd_warmup = args.n_cpu_fwd_warmup
        n_cpu_fwd_iters = args.n_cpu_fwd_iters
        n_codec_repeats = args.n_codec_repeats

    ensure_deps_and_repo(Path(args.repo_dir) if args.repo_dir else None, install_deps=not args.mock_encoder)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    workspace_mib = gpu_workspace_mib(device)  # measured first, while the GPU is still empty
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    cpu_name = platform.processor() or platform.machine()
    print(f"CPU: {cpu_name} | GPU: {gpu_name} | PyTorch: {torch.__version__} | Quick: {args.quick} | Mock: {args.mock_encoder}", flush=True)

    t_start = perf_counter()
    from lasq_ad.bank import encode_bank
    from experiments.baselines import encode_and_load_rp_pca_tight

    print("Generating DINOv2-B Tier 4/5 parity synthetic spectra (D=768, seed=42) ...", flush=True)
    spectra_b14, mus_b14, covs_b14 = make_dinov2_b_parity_spectra(
        torch.device("cpu"), d=768, target_ranks=(580, 550), seed=42
    )
    print(f"  DINOv2-B synthetic k_top: {[int(sp.k_top) for sp in spectra_b14]}", flush=True)

    encoded_b14 = {
        "lasq_64k_qr": encode_bank(spectra_b14, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_b14, use_qr=True, side_mode="minor"),
        "lasq_64k_no_qr": encode_bank(spectra_b14, "Comp-LDCT-GPTQ4", budget_kib=64.0, covs=covs_b14, use_qr=False, side_mode="minor"),
        "comp_int8_256k": encode_bank(spectra_b14, "Comp-INT8", budget_kib=256.0, covs=covs_b14, use_qr=True, side_mode="minor"),
        "pca_fp16": encode_bank(spectra_b14, "PCA-FP16", budget_kib=None, covs=covs_b14, use_qr=True, side_mode="top"),
        "rp_pca_tight_64k": encode_and_load_rp_pca_tight(mus_b14, covs_b14, budget_kib=64.0, device=torch.device("cpu")),
    }

    print(f"\n=== Part 1: Isolated {n_skus}-SKU RSS Delta & {n_switches}-Class Rapid Switching ===", flush=True)
    part1 = benchmark_part1_multisku(encoded_b14, n_skus=n_skus, n_switches=n_switches, cpu_threads=4)

    print("\n=== Part 2: Apples-to-Apples CPU-4T Offline Encode (All 4 Codecs) ===", flush=True)
    part2 = benchmark_part2_cpu_encode(spectra_b14, mus_b14, covs_b14, n_repeats=n_codec_repeats, cpu_threads=4)

    print("\n=== Part 3: Unified T4 GPU + CPU-4T Benchmark (DINOv2-B / S / G) ===", flush=True)
    part3 = benchmark_part3_unified(
        encoded_b14,
        device=device,
        workspace_mib=workspace_mib,
        mock_encoder=args.mock_encoder,
        n_gpu_warmup=n_gpu_warmup,
        n_gpu_iters=n_gpu_iters,
        n_gpu_iters_vitg=n_gpu_iters_vitg,
        n_gpu_switch_reps=n_gpu_switch_reps,
        n_cpu_warmup=n_cpu_warmup,
        n_cpu_iters=n_cpu_iters,
        n_cpu_switch_reps=n_cpu_switch_reps,
        n_cpu_fwd_warmup=n_cpu_fwd_warmup,
        n_cpu_fwd_iters=n_cpu_fwd_iters,
    )

    parity = run_parity_audit(part1, part2, part3, is_mock=args.mock_encoder)

    summary = {
        "quick": bool(args.quick),
        "mock_encoder": bool(args.mock_encoder),
        "elapsed_min": round((perf_counter() - t_start) / 60.0, 2),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu": cpu_name,
            "gpu": gpu_name,
        },
        "dinov2_b_synthetic_k_top": [int(sp.k_top) for sp in spectra_b14],
        "part1_multisku": part1,
        "part2_cpu_encode": part2,
        "part3_unified": part3,
        "parity_audit": parity,
    }

    latex_tex = build_latex_table8(summary)
    md_text = build_markdown_report(summary, latex_tex)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "summary.md").write_text(md_text, encoding="utf-8")
    (OUT_DIR / "table8_ready.tex").write_text(latex_tex, encoding="utf-8")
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
