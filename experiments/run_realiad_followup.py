r"""
Kaggle GPU T4 x2 (auto-parallel) / T4 x1 follow-up experiment script for Real-IAD (30 classes):
  - Track 1 (`--run-dinov2-s`, default ON):
      DINOv2-S/14 (vit_small_patch14_reg4_dinov2.lvd142m, 392+784 px, blocks 5..8 mean, D=384)
      6 arms in ONE single forward pass per class:
        1. s14_pca_fp16       : uncompressed PCA-FP16 reference (exact full-rank)
        2. s14_lasq_full      : Comp-LDCT-GPTQ4 @ 64 KiB cap (fits full complement in ~37 KiB)
        3. s14_pca_gptq4_64k  : PCA-LDCT-GPTQ4  @ 64 KiB (complement vs principal check on Real-IAD)
        4. s14_lasq_16k       : Comp-LDCT-GPTQ4 @ 16 KiB
        5. s14_rtn4_peak_16k  : Comp-LDCT-RTN4  peak @ 16 KiB
        6. s14_oracle_16k     : Comp-FP32 same-column oracle @ 16 KiB
      + Total-memory break-even class counts vs. STFPM-MNV2 / PatchCore-Lite / PaDiM-Lite /
        PatchCore-Edge / PaDiM-Edge using DINOv2-S shared size (31.9 MiB FP16 truncated through block 8).

  - Track 2 (`--run-dinov2-b`, default ON):
      DINOv2-B/14 (vit_base_patch14_reg4_dinov2.lvd142m, 392+784 px, blocks 5..8 mean, D=768)
      16 arms in ONE single forward pass per class (exact byte-matched budgets matching
      `kaggle_tier5_gptq_optimality_dev27.py`):
        16 KiB (9 arms):
          - b14_b4_gptq_16k         (parity anchor vs 81.90% in realiad_gptq4_vs_rtn4.md)
          - b14_b4_rtn_peak_16k     (parity anchor vs 73.89%)
          - b14_b4_rtn_mseclip_16k  (56-grid MSE-optimal clipped RTN, 0 extra bytes)
          - b14_b4_rtn_diagh_16k    (diag(H_gamma)-weighted MSE-optimal clipped RTN, 0 extra bytes)
          - b14_b4_rtn_group64_16k  (Group-64 RTN, byte-matched cols accounting for +22 B/col overhead)
          - b14_b3_gptq_16k         (3-bit GPTQ @ 16 KiB)
          - b14_b3_rtn_peak_16k     (3-bit peak RTN @ 16 KiB)
          - b14_b2_gptq_16k         (2-bit mid-riser symmetric GPTQ @ 16 KiB)
          - b14_b2_rtn_peak_16k     (2-bit mid-riser symmetric peak RTN @ 16 KiB)
        64 KiB (7 arms):
          - b14_b4_gptq_64k         (parity anchor vs 89.15%)
          - b14_b4_rtn_mseclip_64k  (56-grid MSE-optimal clipped RTN @ 64 KiB)
          - b14_b4_rtn_group64_64k  (Group-64 RTN @ 64 KiB, byte-matched cols)
          - b14_b3_gptq_64k         (3-bit GPTQ @ 64 KiB)
          - b14_b3_rtn_peak_64k     (3-bit peak RTN @ 64 KiB)
          - b14_b2_gptq_64k         (2-bit mid-riser symmetric GPTQ @ 64 KiB)
          - b14_b2_rtn_peak_64k     (2-bit mid-riser symmetric peak RTN @ 64 KiB)

  - Track 3 (`--run-vitg-rtn64`, default OFF):
      DINOv2-G/14 (vit_giant_patch14_reg4_dinov2.lvd142m, 672 px single scale, blocks 22..28 mean, D=1536)
      3 arms in ONE single forward pass per class (T4-safe FP16 autocast, batch_size=4 with OOM fallback to 2):
        - vitg_b4_gptq_64k
        - vitg_b4_rtn_peak_64k
        - vitg_oracle_64k

Engineering highlights for Kaggle T4 safety:
  - Per-class outer loop reuses each downloaded/extracted Real-IAD category across all enabled tracks
    before deleting it once, with per-worker temp dirs (`WORK_TMP/gpu{id}`) to prevent T4 x2 races.
  - Streaming FP64 covariance (`OnlineCovAccumulator`) never materializes full token arrays.
  - On-the-fly exact 65,536-bin float16 histogram evaluation (`StreamingFP16HistEvaluator`):
    ~2 MiB RAM per arm (32 MiB total for 16 arms vs ~9.6 GiB buffered maps!), 0 MiB eval VRAM,
    0 MiB map disk usage, and exact tie preservation matching `run_subspacead_g_realiad.py`.
  - Atomic per-class JSON checkpoints (`checkpoints/{track}/{category}.json`) for lossless resume.
  - Auto-parallel T4 x2 (15 classes GPU 0 + 15 classes GPU 1) with graceful T4 x1 / CPU fallback.

Estimated runtimes on Real-IAD (30 classes):
  - Track 1 only (DINOv2-S)      : ~0.8-1.1 h (T4 x2) | ~1.5-2.1 h (T4 x1)
  - Track 2 only (DINOv2-B)      : ~2.2-3.0 h (T4 x2) | ~4.2-5.5 h (T4 x1)
  - Tracks 1 + 2 (default ON)    : ~3.0-4.2 h (T4 x2) | ~5.5-7.5 h (T4 x1)
  - Track 3 only (ViT-g 672 px)  : ~3.5-5.5 h (T4 x2) | ~7.0-11.0 h (T4 x1)

Outputs `/kaggle/working/tier5_realiad_followup.zip`:
  - `per_class.csv`
  - `summary.json`
  - `summary.md` (Markdown + ready-to-paste LaTeX tables, break-even table, parity check, paired stats)
  - `checkpoints/{track}/{category}.json`
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Any
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

REPO_URLS = (
    "https://github.com/simble2k/lasq-ad.git",
)
REPO_DIR = Path("/tmp/lasq-ad")
WORK_TMP = Path("/tmp/sc203_realiad_tier5_tmp")
IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path("/content")
DEFAULT_OUT_DIR = WORK_ROOT / "tier5_realiad_followup"
DEFAULT_OUT_ZIP = WORK_ROOT / "tier5_realiad_followup.zip"

HF_TOKEN_OVERRIDE = ""  # Optional fallback if not using Kaggle Secrets

# Quantizer & container constants matching `kaggle_tier5_gptq_optimality_dev27.py`
DEFAULT_HEADER_OVERHEAD_BYTES = 704  # ~670 B SC3B JSON header + 32 B safety margin
S2_GAMMA = 0.01
GROUP_SIZE = 64
CLIP_ALPHAS = tuple(round(0.45 + 0.01 * i, 2) for i in range(56))  # 0.45 .. 1.00 (56-point grid)

# ViT-g/14 settings matching `experiments/run_subspacead_g_realiad.py`
GIANT_MODEL_NAME = "vit_giant_patch14_reg4_dinov2.lvd142m"
VITG_IMG_SIZE = 672
VITG_BLOCKS = (22, 23, 24, 25, 26, 27, 28)
VITG_BLUR_MODE = "gaussian_k3_s4"
VITG_MTOP_FRAC = 0.01

# Reference shared backbone sizes (MiB, FP16 truncated) & Real-IAD baselines from `tab:realiad`
DINOV2_S_SHARED_MIB = 31.9
DINOV2_B_SHARED_MIB = 124.6
BREAKEVEN_BASELINES: tuple[tuple[str, float, float], ...] = (
    # (name, shared_mib, per_class_kib)
    ("STFPM-MNV2",     0.9,  972.0),
    ("PatchCore-Lite", 0.9,  238.1),
    ("PaDiM-Lite",     2.1,   85.8),
    ("PatchCore-Edge", 0.9, 6250.6),
    ("PaDiM-Edge",     2.1, 2443.9),
)

# Real-IAD DINOv2-B parity anchors from `results/tables/realiad_gptq4_vs_rtn4.md`
EXPECTED_B14_PARITY: dict[str, dict[str, float]] = {
    "b14_b4_gptq_64k":     {"aupro_05_pct": 89.15, "pixel_ap_pct": 40.14, "image_auroc_pct": 87.56},
    "b14_b4_gptq_16k":     {"aupro_05_pct": 81.90, "pixel_ap_pct": 29.45, "image_auroc_pct": 83.24},
    "b14_b4_rtn_peak_16k": {"aupro_05_pct": 73.89, "pixel_ap_pct": 25.07, "image_auroc_pct": 80.00},
}

# ==============================================================================
# Track Arm Specifications
# ==============================================================================
TRACK_DINOV2_S = "dinov2_s"
TRACK_DINOV2_B = "dinov2_b"
TRACK_VITG_RTN64 = "vitg_rtn64"
ALL_TRACKS = (TRACK_DINOV2_S, TRACK_DINOV2_B, TRACK_VITG_RTN64)

# Track 1: DINOv2-S/14 (392+784 px, blocks 5..8, D=384)
S14_ARMS: tuple[dict[str, Any], ...] = (
    {"arm": "s14_pca_fp16",      "recipe": "PCA-FP16",        "budget_kib": None, "bits": 16, "solver": "pca_fp16",       "group": "s14_ref"},
    {"arm": "s14_lasq_full",     "recipe": "Comp-LDCT-GPTQ4", "budget_kib": 64.0, "bits": 4,  "solver": "sc203_gptq4",    "group": "s14_full"},
    {"arm": "s14_pca_gptq4_64k", "recipe": "PCA-LDCT-GPTQ4",  "budget_kib": 64.0, "bits": 4,  "solver": "sc203_pca_gptq", "group": "s14_full"},
    {"arm": "s14_lasq_16k",      "recipe": "Comp-LDCT-GPTQ4", "budget_kib": 16.0, "bits": 4,  "solver": "sc203_gptq4",    "group": "s14_16k"},
    {"arm": "s14_rtn4_peak_16k", "recipe": "Comp-LDCT-RTN4",  "budget_kib": 16.0, "bits": 4,  "solver": "sc203_rtn4",     "group": "s14_16k"},
    {"arm": "s14_oracle_16k",    "recipe": "FP32_ORACLE",     "budget_kib": 16.0, "bits": 32, "solver": "fp32_oracle",    "group": "s14_16k", "match_arm": "s14_lasq_16k"},
)

# Track 2: DINOv2-B/14 (392+784 px, blocks 5..8, D=768) — 16 exact byte-matched arms
B14_ARMS: tuple[dict[str, Any], ...] = (
    # 16 KiB arms (9)
    {"arm": "b14_b4_gptq_16k",        "bits": 4, "solver": "gptq",          "budget_kib": 16.0, "group": "b14_16k_b4"},
    {"arm": "b14_b4_rtn_peak_16k",    "bits": 4, "solver": "rtn_peak",      "budget_kib": 16.0, "group": "b14_16k_b4"},
    {"arm": "b14_b4_rtn_mseclip_16k", "bits": 4, "solver": "rtn_mseclip",   "budget_kib": 16.0, "group": "b14_16k_b4"},
    {"arm": "b14_b4_rtn_diagh_16k",   "bits": 4, "solver": "rtn_diaghclip", "budget_kib": 16.0, "group": "b14_16k_b4"},
    {"arm": "b14_b4_rtn_group64_16k", "bits": 4, "solver": "rtn_group64",   "budget_kib": 16.0, "group": "b14_16k_b4"},
    {"arm": "b14_b3_gptq_16k",        "bits": 3, "solver": "gptq",          "budget_kib": 16.0, "group": "b14_16k_bits"},
    {"arm": "b14_b3_rtn_peak_16k",    "bits": 3, "solver": "rtn_peak",      "budget_kib": 16.0, "group": "b14_16k_bits"},
    {"arm": "b14_b2_gptq_16k",        "bits": 2, "solver": "gptq",          "budget_kib": 16.0, "group": "b14_16k_bits"},
    {"arm": "b14_b2_rtn_peak_16k",    "bits": 2, "solver": "rtn_peak",      "budget_kib": 16.0, "group": "b14_16k_bits"},
    # 64 KiB arms (7)
    {"arm": "b14_b4_gptq_64k",        "bits": 4, "solver": "gptq",          "budget_kib": 64.0, "group": "b14_64k_b4"},
    {"arm": "b14_b4_rtn_mseclip_64k", "bits": 4, "solver": "rtn_mseclip",   "budget_kib": 64.0, "group": "b14_64k_b4"},
    {"arm": "b14_b4_rtn_group64_64k", "bits": 4, "solver": "rtn_group64",   "budget_kib": 64.0, "group": "b14_64k_b4"},
    {"arm": "b14_b3_gptq_64k",        "bits": 3, "solver": "gptq",          "budget_kib": 64.0, "group": "b14_64k_bits"},
    {"arm": "b14_b3_rtn_peak_64k",    "bits": 3, "solver": "rtn_peak",      "budget_kib": 64.0, "group": "b14_64k_bits"},
    {"arm": "b14_b2_gptq_64k",        "bits": 2, "solver": "gptq",          "budget_kib": 64.0, "group": "b14_64k_bits"},
    {"arm": "b14_b2_rtn_peak_64k",    "bits": 2, "solver": "rtn_peak",      "budget_kib": 64.0, "group": "b14_64k_bits"},
)

# Track 3: DINOv2-G/14 (672 px single scale, blocks 22..28, D=1536) — 3 arms
VITG_ARMS: tuple[dict[str, Any], ...] = (
    {"arm": "vitg_b4_gptq_64k",     "bits": 4,  "solver": "gptq",        "budget_kib": 64.0, "group": "vitg_64k"},
    {"arm": "vitg_b4_rtn_peak_64k", "bits": 4,  "solver": "rtn_peak",    "budget_kib": 64.0, "group": "vitg_64k"},
    {"arm": "vitg_oracle_64k",      "bits": 32, "solver": "fp32_oracle", "budget_kib": 64.0, "group": "vitg_64k"},
)

CSV_COLS = [
    "track", "cls", "arm", "group", "bits", "solver", "budget_kib",
    "raw_bytes", "kib", "shared_mib",
    "aupro_05_pct", "aupro_30_pct", "small_aupro_05_pct",
    "pixel_ap_pct", "pixel_auroc_pct", "image_auroc_pct",
    "cols_scale0", "cols_scale1", "k_top_scale0", "k_top_scale1",
    "sides", "adaptive_sides",
    "obj_h_gamma", "obj_h_raw", "build_energy_ratio",
    "delta_spec_norm", "sigma_min_uhat", "orthonorm_fro_err",
    "prop1_delta_lt_1", "prop1_bound_holds",
    "mean_clip_alpha", "encode_ms", "load_ms",
    "n_train", "n_test", "n_anom_without_mask",
]


# ==============================================================================
# Helpers: Token, Repo, Local Real-IAD Discovery, Atomic I/O
# ==============================================================================
def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2))


def get_hf_token() -> str | None:
    if HF_TOKEN_OVERRIDE.strip():
        return HF_TOKEN_OVERRIDE.strip()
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
        repo_dir = REPO_DIR
    if install_deps and repo_dir_override is None and repo_dir == REPO_DIR:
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


def model_param_bytes(model: torch.nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


def load_dinov2_giant_encoder(
    device: torch.device,
    *,
    blocks: tuple[int, ...] = VITG_BLOCKS,
    model_name: str = GIANT_MODEL_NAME,
) -> tuple[torch.nn.Module, int]:
    """Load DINOv2-G/14 truncated after max(blocks), FP16 on CUDA (matching run_subspacead_g_realiad.py)."""
    import timm

    max_block = max(blocks)
    model = timm.create_model(model_name, pretrained=True, dynamic_img_size=True)
    model.blocks = model.blocks[: max_block + 1]
    model = model.eval().requires_grad_(False)
    if device.type == "cuda":
        model = model.half()
    model = model.to(device)
    return model, model_param_bytes(model)


def prewarm_models(tracks: list[str]) -> None:
    """Pre-download weights on CPU before spawning T4 x2 worker processes."""
    from lasq_ad.features import load_dinov2_encoder

    if TRACK_DINOV2_S in tracks:
        print("Pre-warming DINOv2-S/14-reg4 weights on CPU ...", flush=True)
        enc = load_dinov2_encoder(arch="s14", device=torch.device("cpu"), max_block=8)
        del enc
        gc.collect()
    if TRACK_DINOV2_B in tracks:
        print("Pre-warming DINOv2-B/14-reg4 weights on CPU ...", flush=True)
        enc = load_dinov2_encoder(arch="b14", device=torch.device("cpu"), max_block=8)
        del enc
        gc.collect()
    if TRACK_VITG_RTN64 in tracks:
        print("Pre-warming DINOv2-G/14-reg4 weights on CPU ...", flush=True)
        enc, _ = load_dinov2_giant_encoder(torch.device("cpu"), blocks=VITG_BLOCKS)
        del enc
        gc.collect()


# ==============================================================================
# Exact DCT-II Matrix, Byte Accounting, & Tier 5 Quantizers (Dev-27 Exact Parity)
# ==============================================================================
def dct2_matrix_f64(d: int) -> torch.Tensor:
    a = torch.arange(d, dtype=torch.float64)[:, None]
    j = torch.arange(d, dtype=torch.float64)[None, :]
    t = torch.cos(math.pi * (2.0 * j + 1.0) * a / (2.0 * d))
    scale = torch.full((d, 1), math.sqrt(2.0 / d), dtype=torch.float64)
    scale[0, 0] = math.sqrt(1.0 / d)
    return scale * t


def bytes_per_col_solver(dim: int, bits: int, solver: str) -> int:
    """Exact serialized bytes per stored basis column including scale/offset overhead."""
    code_bytes = (dim * bits + 7) // 8
    if solver == "rtn_asym":
        return code_bytes + 4  # 1 FP16 scale + 1 FP16 min offset
    if solver == "rtn_group64":
        n_groups = (dim + GROUP_SIZE - 1) // GROUP_SIZE
        return code_bytes + 2 * n_groups  # 1 FP16 scale per 64 entries (+22 B/col at D=768)
    return code_bytes + 2  # standard per-column symmetric (1 FP16 scale)


def allocate_equal_budget_cols(
    dims: list[int],
    max_cols_per_scale: list[int],
    bits: int,
    solver: str,
    budget_kib: float,
    header_bytes: int = DEFAULT_HEADER_OVERHEAD_BYTES,
) -> tuple[list[int], int]:
    """Exact byte-budget column allocation (equal across scales, capped at D - k_s)."""
    budget_bytes = int(round(budget_kib * 1024.0))
    means_bytes = sum(2 * d for d in dims)  # FP16 mean per scale
    fixed_bytes = int(header_bytes) + means_bytes
    avail = max(0, budget_bytes - fixed_bytes)
    n_scales = len(dims)
    bpc = [bytes_per_col_solver(d, bits, solver) for d in dims]

    cols = [0] * n_scales
    rem = avail
    active = list(range(n_scales))
    while active and rem > 0:
        share = rem // len(active)
        progressed = False
        next_active = []
        for s in active:
            add = min(max_cols_per_scale[s] - cols[s], share // bpc[s])
            if add > 0:
                cols[s] += add
                rem -= add * bpc[s]
                progressed = True
            if cols[s] < max_cols_per_scale[s] and rem >= bpc[s]:
                next_active.append(s)
        if not progressed:
            for s in active:
                if cols[s] < max_cols_per_scale[s] and rem >= bpc[s]:
                    cols[s] += 1
                    rem -= bpc[s]
                    progressed = True
            if not progressed:
                break
        active = next_active

    total_bytes = fixed_bytes + sum(c * b for c, b in zip(cols, bpc))
    assert total_bytes <= budget_bytes, f"Budget exceeded: {total_bytes} > {budget_bytes}"
    return cols, total_bytes


def pack_unsigned_nbits(u_codes: np.ndarray, bits: int) -> bytes:
    """Bit-pack unsigned codes in [0, 2^bits - 1] (shape (D, m)) column-major."""
    u = np.ascontiguousarray(u_codes.T, dtype=np.uint32)
    m, d = u.shape
    mask = (1 << bits) - 1
    if np.any(u > mask):
        raise ValueError(f"Code overflow for {bits}-bit packing")
    n_bytes_col = (d * bits + 7) // 8
    out = np.zeros((m, n_bytes_col), dtype=np.uint8)
    for col_idx in range(m):
        acc = 0
        nbits = 0
        byte_pos = 0
        for val in u[col_idx].tolist():
            acc |= (val & mask) << nbits
            nbits += bits
            while nbits >= 8:
                out[col_idx, byte_pos] = acc & 0xFF
                acc >>= 8
                nbits -= 8
                byte_pos += 1
        if nbits > 0:
            out[col_idx, byte_pos] = acc & 0xFF
    return out.tobytes()


def unpack_unsigned_nbits(buf: bytes, dim: int, m: int, bits: int) -> np.ndarray:
    """Unpack bit-packed codes back to shape (D, m) uint8."""
    n_bytes_col = (dim * bits + 7) // 8
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(m, n_bytes_col)
    mask = (1 << bits) - 1
    out = np.empty((m, dim), dtype=np.uint8)
    for col_idx in range(m):
        acc = 0
        nbits = 0
        j = 0
        for bval in raw[col_idx].tolist():
            acc |= bval << nbits
            nbits += 8
            while nbits >= bits and j < dim:
                out[col_idx, j] = acc & mask
                acc >>= bits
                nbits -= bits
                j += 1
    return out.T.copy()


def build_rotated_hessian_f64(
    cov_f64: torch.Tensor,
    dct_f64: torch.Tensor,
    *,
    gamma: float = S2_GAMMA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact rotated raw Hessian H = T C T^T and damped solver Hessian H_gamma."""
    d = int(cov_f64.shape[0])
    c_d = 0.5 * (cov_f64.detach().cpu().double() + cov_f64.detach().cpu().double().T)
    h_raw = dct_f64 @ c_d @ dct_f64.T
    h_raw = 0.5 * (h_raw + h_raw.T)
    tr_mean = float(torch.trace(c_d).item()) / float(max(d, 1))
    damp = max(float(gamma) * tr_mean, 1e-12) if gamma > 0.0 else 1e-12
    h_g = h_raw.clone()
    h_g.diagonal().add_(damp)
    return h_raw, h_g


def _cholesky_upper_inv_f64(h_p: torch.Tensor) -> torch.Tensor:
    """Compute exact upper-triangular R (float64) such that R^T R = H_p^{-1}."""
    d = int(h_p.shape[0])
    eye = torch.eye(d, dtype=torch.float64)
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


def _make_sym_quantizer(bits: int, s_eff: torch.Tensor):
    if bits == 4:
        def _q(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q_s = torch.clamp(torch.round(x / s_eff), -7.0, 7.0)
            return q_s * s_eff, (q_s + 8.0).to(torch.uint8)
        return _q
    if bits == 3:
        def _q(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q_s = torch.clamp(torch.round(x / s_eff), -3.0, 3.0)
            return q_s * s_eff, (q_s + 4.0).to(torch.uint8)
        return _q
    if bits == 2:
        # 4-level mid-riser symmetric: {-1.5, -0.5, +0.5, +1.5} * s_eff
        def _q(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            u_c = torch.clamp(torch.round(x / s_eff + 1.5), 0.0, 3.0)
            return (u_c - 1.5) * s_eff, u_c.to(torch.uint8)
        return _q
    raise ValueError(f"Unsupported bits={bits}")


def _peak_scales_fp16(w: torch.Tensor, bits: int) -> torch.Tensor:
    max_abs = w.abs().amax(dim=0)
    if bits == 4:
        raw = max_abs / 7.0
    elif bits == 3:
        raw = max_abs / 3.0
    elif bits == 2:
        raw = max_abs * (2.0 / 3.0)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return raw.clamp_min(1e-7).to(torch.float16)


def _choose_mse_clipped_scales_fp16(
    w: torch.Tensor,
    bits: int,
    *,
    row_weights: torch.Tensor | None = None,
    alphas: tuple[float, ...] = CLIP_ALPHAS,
) -> tuple[torch.Tensor, float]:
    """Fine 56-grid per-column MSE-optimal (or diag(H_gamma)-weighted MSE-optimal) FP16 scale search."""
    d, m = int(w.shape[0]), int(w.shape[1])
    max_abs = w.abs().amax(dim=0)
    w_row = (
        torch.ones((d, 1), dtype=torch.float64)
        if row_weights is None
        else row_weights.reshape(d, 1).to(dtype=torch.float64).clamp_min(0.0)
    )
    best_err = torch.full((m,), float("inf"), dtype=torch.float64)
    best_scales = _peak_scales_fp16(w, bits)
    best_alpha = torch.ones((m,), dtype=torch.float64)

    for alpha in sorted(alphas, reverse=True):
        if bits == 4:
            sc_16 = ((alpha * max_abs) / 7.0).clamp_min(1e-7).to(torch.float16)
        elif bits == 3:
            sc_16 = ((alpha * max_abs) / 3.0).clamp_min(1e-7).to(torch.float16)
        elif bits == 2:
            sc_16 = ((alpha * max_abs) * (2.0 / 3.0)).clamp_min(1e-7).to(torch.float16)
        else:
            raise ValueError(f"Unsupported bits={bits}")
        s_eff = sc_16.float().double()
        q_fn = _make_sym_quantizer(bits, s_eff[None, :])
        w_q, _ = q_fn(w)
        err = (w_row * (w - w_q).square()).sum(dim=0)
        better = err < best_err
        if better.any():
            best_err = torch.where(better, err, best_err)
            best_scales = torch.where(better, sc_16, best_scales)
            best_alpha = torch.where(better, torch.full_like(best_alpha, float(alpha)), best_alpha)

    return best_scales, float(best_alpha.mean().item())


def quantize_columns_tier5(
    u_true: torch.Tensor,
    cov_f64: torch.Tensor,
    dct_f64: torch.Tensor,
    *,
    bits: int,
    solver: str,
    gamma: float = S2_GAMMA,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Quantize U_m (D, m) in DCT-rotated space W = T_D U_m using any Tier 5 solver."""
    d, m = int(u_true.shape[0]), int(u_true.shape[1])
    u_d = u_true.detach().cpu().double()
    w = dct_f64 @ u_d
    h_raw, h_g = build_rotated_hessian_f64(cov_f64, dct_f64, gamma=gamma)

    t0 = perf_counter()
    mean_alpha = 1.0

    if solver == "rtn_group64":
        w_hat = torch.empty_like(w)
        u_codes = torch.empty((d, m), dtype=torch.uint8)
        for g0 in range(0, d, GROUP_SIZE):
            g1 = min(d, g0 + GROUP_SIZE)
            wg = w[g0:g1]
            sc_g = _peak_scales_fp16(wg, bits)
            s_eff_g = sc_g.float().double()
            q_fn = _make_sym_quantizer(bits, s_eff_g[None, :])
            w_hat[g0:g1], u_codes[g0:g1] = q_fn(wg)

    elif solver in ("rtn_peak", "rtn_mseclip", "rtn_diaghclip"):
        if solver == "rtn_mseclip":
            scales_16, mean_alpha = _choose_mse_clipped_scales_fp16(w, bits, row_weights=None)
        elif solver == "rtn_diaghclip":
            scales_16, mean_alpha = _choose_mse_clipped_scales_fp16(w, bits, row_weights=torch.diagonal(h_g))
        else:
            scales_16 = _peak_scales_fp16(w, bits)
        s_eff = scales_16.float().double()
        q_fn = _make_sym_quantizer(bits, s_eff[None, :])
        w_hat, u_codes = q_fn(w)

    elif solver == "gptq":
        scales_16 = _peak_scales_fp16(w, bits)
        s_eff = scales_16.float().double()
        q_row_fn = _make_sym_quantizer(bits, s_eff)

        diag_h = torch.diagonal(h_g).tolist()
        perm = torch.tensor(sorted(range(d), key=lambda i: (-float(diag_h[i]), i)), dtype=torch.long)
        inv_perm = torch.argsort(perm)
        h_p = h_g[perm][:, perm]
        r_up = _cholesky_upper_inv_f64(h_p)

        w_work = w[perm].clone()
        w_hat_p = torch.empty_like(w_work)
        u_codes_p = torch.empty((d, m), dtype=torch.uint8)
        for i in range(d):
            w_q, u_c = q_row_fn(w_work[i])
            w_hat_p[i] = w_q
            u_codes_p[i] = u_c
            err = w_work[i] - w_q
            if i + 1 < d:
                coeff = r_up[i, i + 1 :] / r_up[i, i]
                w_work[i + 1 :] -= coeff[:, None] * err[None, :]
        w_hat = w_hat_p[inv_perm]
        u_codes = u_codes_p[inv_perm]
    else:
        raise ValueError(f"Unsupported solver: {solver}")

    encode_ms = (perf_counter() - t0) * 1000.0

    # Verify exact bit-pack round-trip
    u_np = u_codes.numpy()
    packed = pack_unsigned_nbits(u_np, bits)
    unpacked = unpack_unsigned_nbits(packed, d, m, bits)
    assert np.array_equal(unpacked, u_np), f"{bits}-bit pack/unpack mismatch for solver={solver}"

    delta = w_hat - w
    obj_h_gamma = float(torch.sum(delta * (h_g @ delta)).item())
    obj_h_raw = float(torch.sum(delta * (h_raw @ delta)).item())
    delta_spec_norm = float(torch.linalg.matrix_norm(delta, ord=2).item())
    u_hat = dct_f64.T @ w_hat
    svals = torch.linalg.svdvals(u_hat)
    sigma_min = float(svals[-1].item()) if svals.numel() > 0 else 0.0

    return u_hat, {
        "obj_h_gamma": obj_h_gamma,
        "obj_h_raw": obj_h_raw,
        "delta_spec_norm": delta_spec_norm,
        "sigma_min_uhat": sigma_min,
        "prop1_delta_lt_1": float(delta_spec_norm < 1.0),
        "mean_clip_alpha": mean_alpha,
        "encode_ms": encode_ms,
    }


def build_loaded_bank_tier5(
    spectra: list,
    covs_f64: list[torch.Tensor],
    arm_cfg: dict[str, Any],
    device: torch.device,
    dct_cache: dict[int, torch.Tensor],
    *,
    scale_weights: tuple[float, ...] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a byte-matched Tier 5 bank (single-scale ViT-g or dual-scale DINOv2-B)."""
    bits = int(arm_cfg["bits"])
    solver = str(arm_cfg["solver"])
    budget_kib = float(arm_cfg["budget_kib"])
    n_scales = len(spectra)
    sw = list(scale_weights) if scale_weights is not None else ([0.4, 0.6] if n_scales == 2 else [1.0 / n_scales] * n_scales)

    dims = [int(sp.dim) for sp in spectra]
    max_cols = [max(1, int(sp.dim - sp.k_top)) for sp in spectra]
    alloc_bits = 4 if solver == "fp32_oracle" else bits
    alloc_solver = "gptq" if solver == "fp32_oracle" else solver
    cols_per_scale, total_bytes = allocate_equal_budget_cols(
        dims, max_cols, alloc_bits, alloc_solver, budget_kib, DEFAULT_HEADER_OVERHEAD_BYTES
    )

    heads = []
    encode_ms_tot = 0.0
    load_ms_tot = 0.0
    obj_hg_tot = 0.0
    obj_hr_tot = 0.0
    max_delta_norm = 0.0
    min_sigma = float("inf")
    max_ortho_err = 0.0
    ratios = []
    alphas = []
    prop1_all_lt_1 = True
    prop1_all_holds = True

    for sp, cov_f64, m_s in zip(spectra, covs_f64, cols_per_scale):
        d = int(sp.dim)
        u_true = sp.evecs[:, d - m_s : d].detach().cpu().double()
        mu_f32 = sp.mu.detach().cpu().to(torch.float16).float().to(device)
        c_d = 0.5 * (cov_f64.detach().cpu().double() + cov_f64.detach().cpu().double().T)

        if solver == "fp32_oracle":
            t_ld = perf_counter()
            q_d = u_true
            load_ms_tot += (perf_counter() - t_ld) * 1000.0
            delta_norm = 0.0
            sig_min = 1.0
            delta_lt_1 = True
            bound_ok = True
            exact_e = float(torch.trace(u_true.T @ c_d @ u_true).item())
            post_e = float(torch.trace(q_d.T @ c_d @ q_d).item())
            ratio = post_e / max(exact_e, 1e-12)
            ortho_err = float(torch.linalg.matrix_norm(q_d.T @ q_d - torch.eye(m_s, dtype=torch.float64), ord="fro").item())
            alphas.append(1.0)
        else:
            if d not in dct_cache:
                dct_cache[d] = dct2_matrix_f64(d)
            dct_f64 = dct_cache[d]
            u_hat, qdiag = quantize_columns_tier5(u_true, c_d, dct_f64, bits=bits, solver=solver, gamma=S2_GAMMA)
            encode_ms_tot += qdiag["encode_ms"]
            obj_hg_tot += qdiag["obj_h_gamma"]
            obj_hr_tot += qdiag["obj_h_raw"]
            delta_norm = qdiag["delta_spec_norm"]
            sig_min = qdiag["sigma_min_uhat"]
            delta_lt_1 = bool(delta_norm < 1.0)
            alphas.append(qdiag["mean_clip_alpha"])

            t_ld = perf_counter()
            q_d, _ = torch.linalg.qr(u_hat, mode="reduced")
            load_ms_tot += (perf_counter() - t_ld) * 1000.0
            ortho_err = float(torch.linalg.matrix_norm(q_d.T @ q_d - torch.eye(m_s, dtype=torch.float64), ord="fro").item())
            exact_e = float(torch.trace(u_true.T @ c_d @ u_true).item())
            post_e = float(torch.trace(q_d.T @ c_d @ q_d).item())
            ratio = post_e / max(exact_e, 1e-12)
            err_u = u_hat - u_true
            num_bound = float(torch.trace(err_u.T @ c_d @ err_u).item())
            rhs = num_bound / max(sig_min * sig_min, 1e-12)
            bound_ok = (post_e - exact_e) <= (rhs + 1e-6 * max(1.0, abs(rhs)))

        max_delta_norm = max(max_delta_norm, delta_norm)
        min_sigma = min(min_sigma, sig_min)
        max_ortho_err = max(max_ortho_err, ortho_err)
        ratios.append(ratio)
        prop1_all_lt_1 = prop1_all_lt_1 and delta_lt_1
        prop1_all_holds = prop1_all_holds and bound_ok

        heads.append({
            "mu": mu_f32,
            "Q": q_d.float().to(device).contiguous(),
            "side": "minor",
            "dim": d,
            "m": m_s,
            "codec": "fp32" if solver == "fp32_oracle" else f"int{bits}",
        })

    reported_bytes = (
        sum(2 * d + 4 * d * m_s for d, m_s in zip(dims, cols_per_scale))
        if solver == "fp32_oracle"
        else total_bytes
    )
    adaptive_sides = "+".join("top" if int(sp.k_top) <= int(sp.dim) - int(sp.k_top) else "minor" for sp in spectra)
    loaded = {"header": {"sw": sw, "version": "tier5_realiad"}, "heads": heads, "load_ms": load_ms_tot}
    meta = {
        "raw_bytes": int(reported_bytes),
        "cols_per_scale": [int(c) for c in cols_per_scale],
        "k_top_per_scale": [int(sp.k_top) for sp in spectra],
        "sides": "+".join(["minor"] * n_scales),
        "adaptive_sides": adaptive_sides,
        "obj_h_gamma": round(obj_hg_tot, 6),
        "obj_h_raw": round(obj_hr_tot, 6),
        "build_energy_ratio": round(float(np.mean(ratios)), 4),
        "delta_spec_norm": round(max_delta_norm, 5),
        "sigma_min_uhat": round(min_sigma, 5),
        "orthonorm_fro_err": round(max_ortho_err, 6),
        "prop1_delta_lt_1": int(prop1_all_lt_1),
        "prop1_bound_holds": int(prop1_all_holds),
        "mean_clip_alpha": round(float(np.mean(alphas)), 4),
        "encode_ms": round(encode_ms_tot, 3),
        "load_ms": round(load_ms_tot, 3),
    }
    return loaded, meta


def compute_normal_energy_ratio_sc203(
    loaded_bank: dict[str, Any],
    spectra: list,
    covs_f64: list[torch.Tensor],
) -> float:
    """Compute post-QR normal-energy ratio matching head side ('minor' or 'top')."""
    ratios = []
    for head, sp, cov_f64 in zip(loaded_bank["heads"], spectra, covs_f64):
        d, m_s = int(head["dim"]), int(head["m"])
        c_d = 0.5 * (cov_f64.detach().cpu().double() + cov_f64.detach().cpu().double().T)
        q_d = head["Q"].detach().cpu().double()
        if head["side"] == "minor":
            if m_s == 0:
                ratios.append(0.0)
                continue
            u_true = sp.evecs[:, d - m_s : d].detach().cpu().double()
            exact_e = float(torch.trace(u_true.T @ c_d @ u_true).item())
            post_e = float(torch.trace(q_d.T @ c_d @ q_d).item())
            ratios.append(post_e / max(exact_e, 1e-12))
        else:
            tr_c = float(torch.trace(c_d).item())
            u_true = sp.evecs[:, :m_s].detach().cpu().double()
            exact_res = max(tr_c - float(torch.trace(u_true.T @ c_d @ u_true).item()), 0.0)
            post_res = max(tr_c - float(torch.trace(q_d.T @ c_d @ q_d).item()), 0.0)
            ratios.append(post_res / max(exact_res, 1e-12))
    return round(float(np.mean(ratios)), 4)


def build_s14_banks(
    spectra: list,
    covs_f64: list[torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build all 6 Track 1 (DINOv2-S/14) banks using exact official `lasq_ad.bank.encode_bank`."""
    from lasq_ad.bank import encode_bank, load_bank

    banks: dict[str, dict[str, Any]] = {}
    metas: dict[str, dict[str, Any]] = {}
    cols_by_arm: dict[str, list[int]] = {}
    adaptive_sides = "+".join("top" if int(sp.k_top) <= int(sp.dim) - int(sp.k_top) else "minor" for sp in spectra)

    for spec in S14_ARMS:
        arm = spec["arm"]
        recipe = spec["recipe"]
        budget_kib = spec["budget_kib"]
        t0 = perf_counter()

        if recipe == "FP32_ORACLE":
            cols_s = cols_by_arm[spec["match_arm"]]
            heads = []
            max_ortho = 0.0
            for sp, m_s in zip(spectra, cols_s):
                d = int(sp.dim)
                u_true = sp.evecs[:, d - m_s : d].detach().cpu().float().to(device).contiguous()
                mu_f32 = sp.mu.detach().cpu().to(torch.float16).float().to(device)
                if m_s > 0:
                    oe = float(torch.linalg.matrix_norm(u_true.T @ u_true - torch.eye(m_s, device=device), ord="fro").item())
                    max_ortho = max(max_ortho, oe)
                heads.append({"mu": mu_f32, "Q": u_true, "side": "minor", "dim": d, "m": int(m_s), "codec": "fp32"})
            raw_bytes = sum(2 * int(sp.dim) + 4 * int(sp.dim) * int(m) for sp, m in zip(spectra, cols_s))
            loaded = {"header": {"sw": [0.4, 0.6]}, "heads": heads}
            banks[arm] = loaded
            metas[arm] = {
                "raw_bytes": int(raw_bytes),
                "cols_per_scale": [int(c) for c in cols_s],
                "k_top_per_scale": [int(sp.k_top) for sp in spectra],
                "sides": "minor+minor",
                "adaptive_sides": adaptive_sides,
                "obj_h_gamma": 0.0,
                "obj_h_raw": 0.0,
                "build_energy_ratio": 1.0,
                "delta_spec_norm": 0.0,
                "sigma_min_uhat": 1.0,
                "orthonorm_fro_err": round(max_ortho, 6),
                "prop1_delta_lt_1": 1,
                "prop1_bound_holds": 1,
                "mean_clip_alpha": 1.0,
                "encode_ms": round((perf_counter() - t0) * 1000.0, 3),
                "load_ms": 0.0,
            }
        else:
            side_override = "minor" if recipe.startswith("Comp-") else "top"
            # Note: passing covs for INT4 methods; PCA-FP16 does not accept covs.
            enc_kwargs: dict[str, Any] = {"budget_kib": budget_kib, "side_mode": side_override}
            if recipe != "PCA-FP16":
                enc_kwargs["covs"] = covs_f64
            enc = encode_bank(spectra, recipe, **enc_kwargs)
            encode_ms = (perf_counter() - t0) * 1000.0
            loaded = load_bank(enc["payload"], device=device, true_bases=enc["true_bases"], compute_diagnostics=True)
            cols_by_arm[arm] = [int(c) for c in enc["cols_per_scale"]]
            max_ortho = max(float(dg["orthonorm_fro_err"]) for dg in loaded["diagnostics"])
            banks[arm] = loaded
            metas[arm] = {
                "raw_bytes": int(enc["raw_bytes"]),
                "cols_per_scale": [int(c) for c in enc["cols_per_scale"]],
                "k_top_per_scale": [int(sp.k_top) for sp in spectra],
                "sides": "+".join(enc["sides_per_scale"]),
                "adaptive_sides": adaptive_sides,
                "obj_h_gamma": 0.0,
                "obj_h_raw": 0.0,
                "build_energy_ratio": compute_normal_energy_ratio_sc203(loaded, spectra, covs_f64),
                "delta_spec_norm": 0.0,
                "sigma_min_uhat": 1.0,
                "orthonorm_fro_err": round(max_ortho, 6),
                "prop1_delta_lt_1": 1,
                "prop1_bound_holds": 1,
                "mean_clip_alpha": 1.0,
                "encode_ms": round(encode_ms, 3),
                "load_ms": round(float(loaded["load_ms"]), 3),
            }
    return banks, metas


# ==============================================================================
# Ultra-Low-RAM On-the-Fly Exact 65,536-Bin FP16 Histogram Evaluator
# (Exact tie-preserving match to `run_subspacead_g_realiad.py`, ~2 MiB RAM/arm, 0 MiB eval VRAM!)
# ==============================================================================
def _float16_to_ordered_u16(arr_f16: np.ndarray) -> np.ndarray:
    """Order-preserving bijection float16 -> uint16 (merges -0.0 into +0.0)."""
    u = np.ascontiguousarray(arr_f16, dtype=np.float16).view(np.uint16).ravel()
    neg_mask = (u & np.uint16(0x8000)) != 0
    is_neg_zero = u == np.uint16(0x8000)
    out = np.where(neg_mask & (~is_neg_zero), (~u) & np.uint16(0xFFFF), u ^ np.uint16(0x8000))
    return np.where(is_neg_zero, np.uint16(0x8000), out)


class StreamingFP16HistEvaluator:
    """Streaming exact 65,536-bin float16 histogram evaluator across multiple arms simultaneously."""

    def __init__(self, labels: np.ndarray, masks: np.ndarray, arm_names: list[str]) -> None:
        from lasq_ad.metrics import ExtendedLocalization

        self.labels = np.asarray(labels, dtype=np.int64).ravel()
        self.n_test = int(len(self.labels))
        has_mask = masks.reshape(self.n_test, -1).any(axis=1)
        self.valid_loc = ~((self.labels == 1) & (~has_mask))
        self.n_anom_without_mask = int((~self.valid_loc).sum())
        valid_masks = masks if bool(self.valid_loc.all()) else masks[self.valid_loc]
        self.ev = ExtendedLocalization(valid_masks)
        self.region_ids_3d = self.ev.region_ids_3d  # (n_valid, H, W) int32
        self.eval_size = (int(masks.shape[1]), int(masks.shape[2]))

        self.scores: dict[str, np.ndarray] = {k: np.empty(self.n_test, dtype=np.float32) for k in arm_names}
        self.bg_hist: dict[str, np.ndarray] = {k: np.zeros(65536, dtype=np.int64) for k in arm_names}
        self.fg_count: dict[str, np.ndarray] = {k: np.zeros(65536, dtype=np.int64) for k in arm_names}
        self.fg_w0: dict[str, np.ndarray] = {k: np.zeros(65536, dtype=np.float64) for k in arm_names}
        self.fg_w1: dict[str, np.ndarray] = {k: np.zeros(65536, dtype=np.float64) for k in arm_names}
        self.valid_cursor = 0

    def update_chunk(
        self,
        start: int,
        end: int,
        chunk_scores: dict[str, np.ndarray],
        chunk_maps_fp16: dict[str, np.ndarray],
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
        fpr = np.concatenate([[0.0], fp / tot_neg])
        tpr = np.concatenate([[0.0], tp / tot_pos])
        pixel_auroc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5))
        recall = tp / tot_pos
        precision = tp / (tp + fp)
        recall_prev = np.concatenate([[0.0], recall[:-1]])
        pixel_ap = float(np.sum((recall - recall_prev) * precision))

        def _integrate(w_hist: np.ndarray, cap: float) -> float:
            ov = np.concatenate([[0.0], np.cumsum(w_hist[nz])])
            idx = int(np.searchsorted(fpr, cap, side="right")) - 1
            idx = max(0, min(idx, len(fpr) - 1))
            area = float(np.sum((fpr[1 : idx + 1] - fpr[:idx]) * (ov[1 : idx + 1] + ov[:idx]) * 0.5))
            width = cap - fpr[idx]
            if width > 0.0 and idx + 1 < len(fpr):
                end_y = ov[idx] + (ov[idx + 1] - ov[idx]) * width / (fpr[idx + 1] - fpr[idx])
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
        }


# ==============================================================================
# Streaming Feature Extraction & Scoring (Dual-Scale S/B & Single-Scale ViT-g)
# ==============================================================================
@torch.no_grad()
def fit_streaming_dual_scale(
    train_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
) -> tuple[list, list[torch.Tensor]]:
    from experiments.streaming_pca import OnlineCovAccumulator
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches

    in_dtype = torch.float16 if device.type == "cuda" else torch.float32
    accs: list[OnlineCovAccumulator | None] = [None, None]
    for b392, b784 in _iter_batches(train_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        lv392 = encoder.forward_intermediates(
            b392.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        tok392 = (sum(t[0].float() for t in lv392) / float(len(BLOCKS))).to(dtype=in_dtype)
        if accs[0] is None:
            accs[0] = OnlineCovAccumulator(int(tok392.shape[-1]), device=device)
        accs[0].update(tok392)

        lv784 = encoder.forward_intermediates(
            b784.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True,
        )
        tok784 = (sum(t.float() for t in lv784) / float(len(BLOCKS))).to(dtype=in_dtype)
        if accs[1] is None:
            accs[1] = OnlineCovAccumulator(int(tok784.shape[-1]), device=device)
        accs[1].update(tok784)

    spectra, covs = [], []
    for acc in accs:
        assert acc is not None
        sp, cov = acc.finalize(ev_threshold=0.99)
        spectra.append(sp)
        covs.append(cov)
    return spectra, covs


@torch.no_grad()
def score_dual_scale_streaming_hist(
    test_paths: list[Path],
    labels: np.ndarray,
    masks: np.ndarray,
    encoder: torch.nn.Module,
    banks: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
    chunk_size: int = 256,
) -> dict[str, dict[str, Any]]:
    """Single-pass chunked extraction -> score all arms at 224x224 -> upsample to mask size (256x256)
    -> update exact 65,536-bin FP16 histogram immediately (zero map buffering!)."""
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches
    from lasq_ad.scoring import score_multiscale_bank

    in_dtype = torch.float16 if device.type == "cuda" else torch.float32
    arm_names = list(banks.keys())
    hist_ev = StreamingFP16HistEvaluator(labels, masks, arm_names)
    eval_size = hist_ev.eval_size

    n_test = len(test_paths)
    for start in range(0, n_test, chunk_size):
        chunk = test_paths[start : start + chunk_size]
        end = start + len(chunk)
        t392_l, t784_l = [], []
        for b392, b784 in _iter_batches(chunk, "full-frame", batch_size, sizes=SIZES, workers=workers):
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
        chunk_scores: dict[str, np.ndarray] = {}
        chunk_maps16: dict[str, np.ndarray] = {}
        for arm in arm_names:
            s, m = score_multiscale_bank(toks, banks[arm], device, out_size=(224, 224), batch_size=32)
            chunk_scores[arm] = s.float().cpu().numpy().astype(np.float32)
            if (int(m.shape[-2]), int(m.shape[-1])) != eval_size:
                m = F.interpolate(
                    m[:, None].float(), size=eval_size, mode="bilinear", align_corners=False
                )[:, 0]
            chunk_maps16[arm] = m.clamp(min=-65000.0, max=65000.0).to(torch.float16).cpu().numpy()

        hist_ev.update_chunk(start, end, chunk_scores, chunk_maps16)
        del toks, t392_l, t784_l, chunk_scores, chunk_maps16

    return {arm: hist_ev.finalize_arm(arm) for arm in arm_names}


@torch.no_grad()
def _forward_vitg_batch(
    batch_img: torch.Tensor,
    encoder: torch.nn.Module,
    device: torch.device,
) -> torch.Tensor:
    is_cuda = device.type == "cuda"
    dtype = torch.float16 if is_cuda else torch.float32
    x = batch_img.to(device=device, dtype=dtype, non_blocking=is_cuda)
    if is_cuda:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            levels = encoder.forward_intermediates(
                x, indices=list(VITG_BLOCKS), norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
            )
    else:
        levels = encoder.forward_intermediates(
            x, indices=list(VITG_BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
    acc = levels[0][0].float()
    for t in levels[1:]:
        acc = acc + t[0].float()
    return acc / float(len(levels))


@torch.no_grad()
def fit_streaming_vitg(
    train_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 4,
    workers: int = 4,
) -> tuple[list, list[torch.Tensor]]:
    from experiments.streaming_pca import OnlineCovAccumulator
    from lasq_ad.features import IMAGENET_MEAN, IMAGENET_STD, _iter_batches

    dim = int(getattr(encoder, "embed_dim", 1536))
    acc = OnlineCovAccumulator(dim=dim, device=device)
    for (batch_img,) in _iter_batches(
        train_paths, "full-frame", batch_size,
        sizes=(VITG_IMG_SIZE,), mean=IMAGENET_MEAN, std=IMAGENET_STD, workers=workers,
    ):
        toks = _forward_vitg_batch(batch_img, encoder, device)
        acc.update(toks)
        del toks
    sp, cov = acc.finalize(ev_threshold=0.99)
    return [sp], [cov]


@torch.no_grad()
def score_vitg_streaming_hist(
    test_paths: list[Path],
    labels: np.ndarray,
    masks: np.ndarray,
    encoder: torch.nn.Module,
    banks: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 4,
    workers: int = 4,
) -> dict[str, dict[str, Any]]:
    """Single-pass ViT-g 672 px test scoring into exact FP16 histograms (0 MiB map storage)."""
    from lasq_ad.features import IMAGENET_MEAN, IMAGENET_STD, _iter_batches
    from lasq_ad.scoring import score_multiscale_bank

    arm_names = list(banks.keys())
    hist_ev = StreamingFP16HistEvaluator(labels, masks, arm_names)
    eval_size = hist_ev.eval_size

    cursor = 0
    for (batch_img,) in _iter_batches(
        test_paths, "full-frame", batch_size,
        sizes=(VITG_IMG_SIZE,), mean=IMAGENET_MEAN, std=IMAGENET_STD, workers=workers,
    ):
        bsz = int(batch_img.shape[0])
        toks = _forward_vitg_batch(batch_img, encoder, device).half()
        chunk_scores: dict[str, np.ndarray] = {}
        chunk_maps16: dict[str, np.ndarray] = {}
        for arm in arm_names:
            s, m = score_multiscale_bank(
                [toks], banks[arm], device,
                out_size=eval_size, blur_mode=VITG_BLUR_MODE,
                mtop_frac=VITG_MTOP_FRAC, batch_size=bsz,
            )
            chunk_scores[arm] = s.float().cpu().numpy().astype(np.float32)
            chunk_maps16[arm] = m.clamp(min=-65000.0, max=65000.0).to(torch.float16).cpu().numpy()
        hist_ev.update_chunk(cursor, cursor + bsz, chunk_scores, chunk_maps16)
        cursor += bsz
        del toks, chunk_scores, chunk_maps16

    return {arm: hist_ev.finalize_arm(arm) for arm in arm_names}


# ==============================================================================
# Paired Statistical Tests (10,000 Bootstrap + Wilcoxon + Holm, +/- 0.50 pp)
# ==============================================================================
def paired_stats_family(
    diffs_by_name: dict[str, np.ndarray],
    *,
    margin_pp: float = 0.50,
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
            verdict = "better" if out[k]["delta_pp"] > 0 else "worse"
        else:
            verdict = "inconclusive"
        out[k]["verdict"] = verdict
    return out


def compute_breakeven_table(shared_mib: float, class_kib: float) -> dict[str, dict[str, Any]]:
    """Total-memory break-even class counts: S_ours + N*c_ours <= S_base + N*c_base."""
    out: dict[str, dict[str, Any]] = {}
    for name, b_shared_mib, b_class_kib in BREAKEVEN_BASELINES:
        diff_kib = b_class_kib - class_kib
        if diff_kib <= 0.0:
            be = None
        elif shared_mib <= b_shared_mib:
            be = 1
        else:
            be = int(math.ceil(((shared_mib - b_shared_mib) * 1024.0) / diff_kib))
        out[name] = {
            "baseline_shared_mib": b_shared_mib,
            "baseline_class_kib": b_class_kib,
            "ours_shared_mib": round(shared_mib, 3),
            "ours_class_kib": round(class_kib, 3),
            "breakeven_classes": be,
        }
    return out


# ==============================================================================
# Row Builder
# ==============================================================================
def _make_row(
    *,
    track: str,
    cls: str,
    spec: dict[str, Any],
    meta: dict[str, Any],
    ev: dict[str, Any],
    shared_mib: float,
    n_train: int,
    n_test: int,
) -> dict[str, Any]:
    cols = meta["cols_per_scale"]
    ktops = meta["k_top_per_scale"]
    small_v = ev.get("small_aupro_05")
    return {
        "track": track,
        "cls": cls,
        "arm": spec["arm"],
        "group": spec["group"],
        "bits": int(spec["bits"]),
        "solver": str(spec["solver"]),
        "budget_kib": "" if spec["budget_kib"] is None else float(spec["budget_kib"]),
        "raw_bytes": int(meta["raw_bytes"]),
        "kib": round(float(meta["raw_bytes"]) / 1024.0, 3),
        "shared_mib": round(float(shared_mib), 3),
        "aupro_05_pct": round(100.0 * float(ev["aupro_05"]), 4),
        "aupro_30_pct": round(100.0 * float(ev["aupro_30"]), 4),
        "small_aupro_05_pct": "" if small_v is None else round(100.0 * float(small_v), 4),
        "pixel_ap_pct": round(100.0 * float(ev["pixel_ap"]), 4),
        "pixel_auroc_pct": round(100.0 * float(ev["pixel_auroc"]), 4),
        "image_auroc_pct": round(100.0 * float(ev["image_auroc"]), 4),
        "cols_scale0": int(cols[0]) if len(cols) >= 1 else 0,
        "cols_scale1": int(cols[1]) if len(cols) >= 2 else "",
        "k_top_scale0": int(ktops[0]) if len(ktops) >= 1 else 0,
        "k_top_scale1": int(ktops[1]) if len(ktops) >= 2 else "",
        "sides": str(meta["sides"]),
        "adaptive_sides": str(meta["adaptive_sides"]),
        "obj_h_gamma": meta["obj_h_gamma"],
        "obj_h_raw": meta["obj_h_raw"],
        "build_energy_ratio": meta["build_energy_ratio"],
        "delta_spec_norm": meta["delta_spec_norm"],
        "sigma_min_uhat": meta["sigma_min_uhat"],
        "orthonorm_fro_err": meta["orthonorm_fro_err"],
        "prop1_delta_lt_1": meta["prop1_delta_lt_1"],
        "prop1_bound_holds": meta["prop1_bound_holds"],
        "mean_clip_alpha": meta["mean_clip_alpha"],
        "encode_ms": meta["encode_ms"],
        "load_ms": meta["load_ms"],
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_anom_without_mask": int(ev["n_anom_without_mask"]),
    }


# ==============================================================================
# Per-Worker Loop (Reuses Extracted Real-IAD Images Across All Enabled Tracks!)
# ==============================================================================
def _checkpoint_path(out_dir: Path, track: str, cat: str) -> Path:
    return out_dir / "checkpoints" / track / f"{cat}.json"


def run_worker(
    categories: list[str],
    tracks: list[str],
    gpu_id: int,
    *,
    out_dir: Path,
    batch_size: int,
    vitg_batch_size: int,
    workers: int,
    chunk_size: int,
    no_resume: bool,
) -> None:
    from lasq_ad.features import load_dinov2_encoder
    from experiments.datasets.realiad import (
        cleanup_realiad_category,
        ensure_realiad_jsons,
        load_realiad_category,
        prepare_realiad_category_images,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    # Per-worker temp dir guarantees zero race conditions across T4 x2 workers
    worker_tmp = WORK_TMP / f"gpu{max(gpu_id, 0)}"
    worker_tmp.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available() and gpu_id >= 0:
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    tag = f"[GPU{gpu_id if gpu_id >= 0 else 0}]"
    local_root = find_realiad_local()
    hf_token = get_hf_token()
    jsons_dir = ensure_realiad_jsons(WORK_TMP / "shared_jsons", local_root=local_root, hf_token=hf_token)

    dct_cache: dict[int, torch.Tensor] = {}

    for idx, cat in enumerate(categories, 1):
        pending_tracks = [
            tr for tr in tracks if no_resume or not _checkpoint_path(out_dir, tr, cat).is_file()
        ]
        if not pending_tracks:
            print(f"{tag} [{idx}/{len(categories)}] {cat}: all tracks resumed", flush=True)
            continue

        t_cat = perf_counter()
        cat_img_dir, should_cleanup = prepare_realiad_category_images(
            cat, worker_tmp, local_root=local_root, hf_token=hf_token
        )
        try:
            split = load_realiad_category(cat_img_dir, jsons_dir, cat, mask_size=(256, 256))
            print(
                f"{tag} [{idx}/{len(categories)}] {cat}: train={len(split.train_paths)}, "
                f"test={len(split.test_paths)} | pending={pending_tracks}",
                flush=True,
            )

            # --- Track 1: DINOv2-S/14 (6 arms) ---
            if TRACK_DINOV2_S in pending_tracks:
                t0 = perf_counter()
                enc_s = load_dinov2_encoder(arch="s14", device=device, max_block=8)
                shared_s_mib = model_param_bytes(enc_s) / (1024.0 * 1024.0)
                spectra_s, covs_s = fit_streaming_dual_scale(
                    split.train_paths, enc_s, device, batch_size=batch_size, workers=workers
                )
                banks_s, metas_s = build_s14_banks(spectra_s, covs_s, device)
                evs_s = score_dual_scale_streaming_hist(
                    split.test_paths, split.labels, split.masks, enc_s, banks_s, device,
                    batch_size=batch_size, workers=workers, chunk_size=chunk_size,
                )
                rows_s = [
                    _make_row(
                        track=TRACK_DINOV2_S, cls=cat, spec=sp, meta=metas_s[sp["arm"]],
                        ev=evs_s[sp["arm"]], shared_mib=shared_s_mib,
                        n_train=len(split.train_paths), n_test=len(split.test_paths),
                    )
                    for sp in S14_ARMS
                ]
                atomic_write_json(
                    _checkpoint_path(out_dir, TRACK_DINOV2_S, cat),
                    {"track": TRACK_DINOV2_S, "category": cat, "shared_mib": round(shared_s_mib, 3),
                     "elapsed_s": round(perf_counter() - t0, 2), "rows": rows_s},
                )
                rm = {r["arm"]: r for r in rows_s}
                print(
                    f"{tag}   [DINOv2-S] {cat} ({(perf_counter() - t0)/60:.1f}m) | "
                    f"PCA16={rm['s14_pca_fp16']['aupro_05_pct']:.2f} "
                    f"Full={rm['s14_lasq_full']['aupro_05_pct']:.2f}({rm['s14_lasq_full']['kib']:.1f}K) "
                    f"16kGPTQ={rm['s14_lasq_16k']['aupro_05_pct']:.2f} "
                    f"16kRTN={rm['s14_rtn4_peak_16k']['aupro_05_pct']:.2f}",
                    flush=True,
                )
                del enc_s, spectra_s, covs_s, banks_s, metas_s, evs_s, rows_s
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # --- Track 2: DINOv2-B/14 (16 arms) ---
            if TRACK_DINOV2_B in pending_tracks:
                t0 = perf_counter()
                enc_b = load_dinov2_encoder(arch="b14", device=device, max_block=8)
                shared_b_mib = model_param_bytes(enc_b) / (1024.0 * 1024.0)
                spectra_b, covs_b = fit_streaming_dual_scale(
                    split.train_paths, enc_b, device, batch_size=batch_size, workers=workers
                )
                banks_b: dict[str, dict[str, Any]] = {}
                metas_b: dict[str, dict[str, Any]] = {}
                for sp in B14_ARMS:
                    bk, mt = build_loaded_bank_tier5(spectra_b, covs_b, sp, device, dct_cache, scale_weights=(0.4, 0.6))
                    banks_b[sp["arm"]] = bk
                    metas_b[sp["arm"]] = mt
                evs_b = score_dual_scale_streaming_hist(
                    split.test_paths, split.labels, split.masks, enc_b, banks_b, device,
                    batch_size=batch_size, workers=workers, chunk_size=chunk_size,
                )
                rows_b = [
                    _make_row(
                        track=TRACK_DINOV2_B, cls=cat, spec=sp, meta=metas_b[sp["arm"]],
                        ev=evs_b[sp["arm"]], shared_mib=shared_b_mib,
                        n_train=len(split.train_paths), n_test=len(split.test_paths),
                    )
                    for sp in B14_ARMS
                ]
                atomic_write_json(
                    _checkpoint_path(out_dir, TRACK_DINOV2_B, cat),
                    {"track": TRACK_DINOV2_B, "category": cat, "shared_mib": round(shared_b_mib, 3),
                     "elapsed_s": round(perf_counter() - t0, 2), "rows": rows_b},
                )
                rm = {r["arm"]: r for r in rows_b}
                print(
                    f"{tag}   [DINOv2-B] {cat} ({(perf_counter() - t0)/60:.1f}m) | "
                    f"64kG={rm['b14_b4_gptq_64k']['aupro_05_pct']:.2f} "
                    f"16kG={rm['b14_b4_gptq_16k']['aupro_05_pct']:.2f} "
                    f"Peak={rm['b14_b4_rtn_peak_16k']['aupro_05_pct']:.2f} "
                    f"Clip={rm['b14_b4_rtn_mseclip_16k']['aupro_05_pct']:.2f} "
                    f"DiagH={rm['b14_b4_rtn_diagh_16k']['aupro_05_pct']:.2f} "
                    f"G64={rm['b14_b4_rtn_group64_16k']['aupro_05_pct']:.2f}",
                    flush=True,
                )
                del enc_b, spectra_b, covs_b, banks_b, metas_b, evs_b, rows_b
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # --- Track 3: DINOv2-G/14 672 px blocks 22..28 (3 arms, optional) ---
            if TRACK_VITG_RTN64 in pending_tracks:
                t0 = perf_counter()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                enc_g, shared_g_bytes = load_dinov2_giant_encoder(device, blocks=VITG_BLOCKS)
                shared_g_mib = shared_g_bytes / (1024.0 * 1024.0)
                cur_bs = int(vitg_batch_size)
                try:
                    try:
                        spectra_g, covs_g = fit_streaming_vitg(
                            split.train_paths, enc_g, device, batch_size=cur_bs, workers=workers
                        )
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and cur_bs > 1:
                            print(f"{tag}   [ViT-g] OOM at bs={cur_bs}; retrying bs=2 ...", flush=True)
                            cur_bs = max(1, cur_bs // 2)
                            torch.cuda.empty_cache()
                            spectra_g, covs_g = fit_streaming_vitg(
                                split.train_paths, enc_g, device, batch_size=cur_bs, workers=workers
                            )
                        else:
                            raise
                    banks_g: dict[str, dict[str, Any]] = {}
                    metas_g: dict[str, dict[str, Any]] = {}
                    for sp in VITG_ARMS:
                        bk, mt = build_loaded_bank_tier5(spectra_g, covs_g, sp, device, dct_cache, scale_weights=(1.0,))
                        banks_g[sp["arm"]] = bk
                        metas_g[sp["arm"]] = mt
                    evs_g = score_vitg_streaming_hist(
                        split.test_paths, split.labels, split.masks, enc_g, banks_g, device,
                        batch_size=cur_bs, workers=workers,
                    )
                finally:
                    del enc_g
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                rows_g = [
                    _make_row(
                        track=TRACK_VITG_RTN64, cls=cat, spec=sp, meta=metas_g[sp["arm"]],
                        ev=evs_g[sp["arm"]], shared_mib=shared_g_mib,
                        n_train=len(split.train_paths), n_test=len(split.test_paths),
                    )
                    for sp in VITG_ARMS
                ]
                atomic_write_json(
                    _checkpoint_path(out_dir, TRACK_VITG_RTN64, cat),
                    {"track": TRACK_VITG_RTN64, "category": cat, "shared_mib": round(shared_g_mib, 3),
                     "elapsed_s": round(perf_counter() - t0, 2), "rows": rows_g},
                )
                rm = {r["arm"]: r for r in rows_g}
                print(
                    f"{tag}   [ViT-g] {cat} ({(perf_counter() - t0)/60:.1f}m) | "
                    f"64kG={rm['vitg_b4_gptq_64k']['aupro_05_pct']:.2f} "
                    f"RTN={rm['vitg_b4_rtn_peak_64k']['aupro_05_pct']:.2f} "
                    f"Oracle={rm['vitg_oracle_64k']['aupro_05_pct']:.2f}",
                    flush=True,
                )
                del spectra_g, covs_g, banks_g, metas_g, evs_g, rows_g

            print(f"{tag}   finished {cat} total {(perf_counter() - t_cat)/60:.1f}m", flush=True)
            del split
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        finally:
            if should_cleanup:
                cleanup_realiad_category(worker_tmp, cat)


# ==============================================================================
# Consolidated Report Generation (CSV, JSON, Markdown + LaTeX, Break-Even, Zip)
# ==============================================================================
def _mean_dict(sub: list[dict[str, Any]]) -> dict[str, float]:
    keys = ("kib", "aupro_05_pct", "aupro_30_pct", "pixel_ap_pct", "pixel_auroc_pct",
            "image_auroc_pct", "build_energy_ratio", "obj_h_gamma", "sigma_min_uhat",
            "cols_scale0", "mean_clip_alpha", "encode_ms")
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in sub if r.get(k, "") != ""]
        out[k] = round(float(np.mean(vals)), 4) if vals else 0.0
    if all(r.get("cols_scale1", "") != "" for r in sub):
        out["cols_scale1"] = round(float(np.mean([float(r["cols_scale1"]) for r in sub])), 2)
    return out


def _latex_escape(s: str) -> str:
    return s.replace("_", "\\_")


def build_outputs(
    out_dir: Path,
    out_zip: Path,
    categories: list[str],
    tracks: list[str],
    *,
    smoke_test: bool,
    self_test: bool,
    elapsed_min: float,
    mode: str,
) -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    missing: list[str] = []
    measured_shared: dict[str, list[float]] = {tr: [] for tr in tracks}
    for tr in tracks:
        for cat in categories:
            ckpt = _checkpoint_path(out_dir, tr, cat)
            if not ckpt.is_file():
                missing.append(f"{tr}/{cat}")
                continue
            doc = json.loads(ckpt.read_text(encoding="utf-8"))
            all_rows.extend(doc["rows"])
            if "shared_mib" in doc:
                measured_shared[tr].append(float(doc["shared_mib"]))
    if missing:
        raise RuntimeError(f"Missing checkpoints: {missing[:10]} (total {len(missing)})")

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus else ["cpu"]

    summary: dict[str, Any] = {
        "smoke_test": bool(smoke_test),
        "self_test": bool(self_test),
        "n_classes": len(categories),
        "tracks": list(tracks),
        "mode": mode,
        "elapsed_min": round(elapsed_min, 2),
        "row_count": len(all_rows),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "gpus": gpu_names},
        "means": {},
    }

    arm_order_by_track: dict[str, list[str]] = {
        TRACK_DINOV2_S: [a["arm"] for a in S14_ARMS],
        TRACK_DINOV2_B: [a["arm"] for a in B14_ARMS],
        TRACK_VITG_RTN64: [a["arm"] for a in VITG_ARMS],
    }

    for tr in tracks:
        summary["means"][tr] = {}
        for arm in arm_order_by_track[tr]:
            sub = [r for r in all_rows if r["track"] == tr and r["arm"] == arm]
            if sub:
                summary["means"][tr][arm] = _mean_dict(sub)

    # Total-memory break-even class counts for Track 1 (DINOv2-S, 31.9 MiB ref + measured)
    if TRACK_DINOV2_S in tracks and summary["means"].get(TRACK_DINOV2_S):
        s_meas = float(np.mean(measured_shared[TRACK_DINOV2_S])) if measured_shared[TRACK_DINOV2_S] else DINOV2_S_SHARED_MIB
        be_block: dict[str, Any] = {
            "dinov2_s_shared_mib_ref": DINOV2_S_SHARED_MIB,
            "dinov2_s_shared_mib_measured": round(s_meas, 3),
            "arms": {},
        }
        for arm in ("s14_lasq_full", "s14_lasq_16k", "s14_pca_fp16"):
            if arm in summary["means"][TRACK_DINOV2_S]:
                c_kib = float(summary["means"][TRACK_DINOV2_S][arm]["kib"])
                be_block["arms"][arm] = compute_breakeven_table(DINOV2_S_SHARED_MIB, c_kib)
        be_block["dinov2_b_64k_ref"] = compute_breakeven_table(DINOV2_B_SHARED_MIB, 64.0)
        summary["breakeven_dinov2_s"] = be_block

    # Parity check on Track 2 (DINOv2-B) vs realiad_gptq4_vs_rtn4.md
    if TRACK_DINOV2_B in tracks and len(categories) == 30:
        parity: dict[str, Any] = {}
        for arm, exp_dict in EXPECTED_B14_PARITY.items():
            obs_dict = summary["means"][TRACK_DINOV2_B].get(arm)
            if obs_dict:
                parity[arm] = {
                    k: {"observed": obs_dict[k], "expected": v, "delta_pp": round(obs_dict[k] - v, 4)}
                    for k, v in exp_dict.items()
                }
        summary["parity_check_b14"] = parity

    # Paired statistical contrasts (10,000 bootstrap + Wilcoxon + Holm, +/- 0.50 pp margin)
    def _family(track: str, pairs: list[tuple[str, str, str]]) -> dict[str, Any]:
        by_arm: dict[str, dict[str, float]] = {}
        for r in all_rows:
            if r["track"] == track:
                by_arm.setdefault(r["arm"], {})[r["cls"]] = float(r["aupro_05_pct"])
        diffs = {
            label: np.array([by_arm[a][c] - by_arm[b][c] for c in categories], dtype=np.float64)
            for label, a, b in pairs
            if a in by_arm and b in by_arm
        }
        return paired_stats_family(diffs, margin_pp=0.50, n_boot=10_000, seed=203)

    if len(categories) >= 5:
        summary["paired_stats"] = {}
        if TRACK_DINOV2_S in tracks:
            summary["paired_stats"]["dinov2_s"] = _family(TRACK_DINOV2_S, [
                ("s14_lasq_full_minus_pca_fp16",      "s14_lasq_full", "s14_pca_fp16"),
                ("s14_lasq_full_minus_pca_gptq4_64k", "s14_lasq_full", "s14_pca_gptq4_64k"),
                ("s14_lasq_16k_minus_rtn4_peak_16k",  "s14_lasq_16k",  "s14_rtn4_peak_16k"),
                ("s14_lasq_16k_minus_oracle_16k",     "s14_lasq_16k",  "s14_oracle_16k"),
                ("s14_lasq_full_minus_lasq_16k",      "s14_lasq_full", "s14_lasq_16k"),
            ])
        if TRACK_DINOV2_B in tracks:
            summary["paired_stats"]["dinov2_b_16k"] = _family(TRACK_DINOV2_B, [
                ("b14_16k_gptq_minus_rtn_peak",    "b14_b4_gptq_16k", "b14_b4_rtn_peak_16k"),
                ("b14_16k_gptq_minus_rtn_mseclip", "b14_b4_gptq_16k", "b14_b4_rtn_mseclip_16k"),
                ("b14_16k_gptq_minus_rtn_diagh",   "b14_b4_gptq_16k", "b14_b4_rtn_diagh_16k"),
                ("b14_16k_gptq_minus_rtn_group64", "b14_b4_gptq_16k", "b14_b4_rtn_group64_16k"),
                ("b14_16k_b3_gptq_minus_rtn_peak", "b14_b3_gptq_16k", "b14_b3_rtn_peak_16k"),
                ("b14_16k_b2_gptq_minus_rtn_peak", "b14_b2_gptq_16k", "b14_b2_rtn_peak_16k"),
            ])
            summary["paired_stats"]["dinov2_b_64k"] = _family(TRACK_DINOV2_B, [
                ("b14_64k_gptq_minus_rtn_mseclip", "b14_b4_gptq_64k", "b14_b4_rtn_mseclip_64k"),
                ("b14_64k_gptq_minus_rtn_group64", "b14_b4_gptq_64k", "b14_b4_rtn_group64_64k"),
                ("b14_64k_b3_gptq_minus_rtn_peak", "b14_b3_gptq_64k", "b14_b3_rtn_peak_64k"),
                ("b14_64k_b2_gptq_minus_rtn_peak", "b14_b2_gptq_64k", "b14_b2_rtn_peak_64k"),
                ("b14_64k_b3_gptq_minus_b4_gptq",  "b14_b3_gptq_64k", "b14_b4_gptq_64k"),
                ("b14_64k_b2_gptq_minus_b4_gptq",  "b14_b2_gptq_64k", "b14_b4_gptq_64k"),
            ])
        if TRACK_VITG_RTN64 in tracks:
            summary["paired_stats"]["vitg_rtn64"] = _family(TRACK_VITG_RTN64, [
                ("vitg_64k_gptq_minus_rtn_peak",   "vitg_b4_gptq_64k",     "vitg_b4_rtn_peak_64k"),
                ("vitg_64k_gptq_minus_oracle",     "vitg_b4_gptq_64k",     "vitg_oracle_64k"),
                ("vitg_64k_rtn_peak_minus_oracle", "vitg_b4_rtn_peak_64k", "vitg_oracle_64k"),
            ])

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build Markdown report with ready-to-paste LaTeX tables
    md: list[str] = [
        f"# Tier 5 Real-IAD Follow-Up ({len(categories)} classes)",
        "",
        f"- Mode: `{mode}` | Tracks: `{tracks}` | Smoke: `{smoke_test}` | Self-test: `{self_test}`",
        f"- Elapsed: `{summary['elapsed_min']} min` | GPUs: `{gpu_names}` | Rows: `{len(all_rows)}`",
        "",
    ]

    if "parity_check_b14" in summary:
        md += [
            "## Parity Check vs. `realiad_gptq4_vs_rtn4.md` (DINOv2-B, 30 classes)",
            "| Arm | Metric | Observed | Expected | Delta (pp) |",
            "|---|---|---:|---:|---:|",
        ]
        for arm, md_d in summary["parity_check_b14"].items():
            for metric, vals in md_d.items():
                md.append(f"| `{arm}` | `{metric}` | {vals['observed']:.2f} | {vals['expected']:.2f} | {vals['delta_pp']:+.3f} |")
        md.append("")

    for tr, title in (
        (TRACK_DINOV2_S, "Track 1 — DINOv2-S/14 (392+784 px, blocks 5..8, D=384)"),
        (TRACK_DINOV2_B, "Track 2 — DINOv2-B/14 (392+784 px, blocks 5..8, D=768, byte-matched)"),
        (TRACK_VITG_RTN64, "Track 3 — DINOv2-G/14 (672 px, blocks 22..28, D=1536)"),
    ):
        if tr not in tracks or not summary["means"].get(tr):
            continue
        md += [
            f"## {title}",
            "| Arm | KiB | Cols | **AUP@5** | AUP@30 | Pix.AP | I-AUC | Ratio | Obj($H_\\gamma$) | Enc(ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in arm_order_by_track[tr]:
            if arm not in summary["means"][tr]:
                continue
            e = summary["means"][tr][arm]
            cols_s = f"{e['cols_scale0']:.0f}/{e['cols_scale1']:.0f}" if "cols_scale1" in e else f"{e['cols_scale0']:.0f}"
            md.append(
                f"| `{arm}` | {e['kib']:.1f} | {cols_s} | **{e['aupro_05_pct']:.2f}** | "
                f"{e['aupro_30_pct']:.2f} | {e['pixel_ap_pct']:.2f} | {e['image_auroc_pct']:.2f} | "
                f"{e['build_energy_ratio']:.2f}x | {e['obj_h_gamma']:.3f} | {e['encode_ms']:.1f} |"
            )
        md.append("")

    if "breakeven_dinov2_s" in summary:
        be = summary["breakeven_dinov2_s"]
        md += [
            f"## Total-Memory Break-Even Class Counts (DINOv2-S shared = {be['dinov2_s_shared_mib_ref']:.1f} MiB FP16; measured = {be['dinov2_s_shared_mib_measured']:.2f} MiB)",
            "| Baseline | Base Shared (MiB) | Base Class (KiB) | `s14_lasq_full` | `s14_lasq_16k` | `s14_pca_fp16` | DINOv2-B 64 KiB ref |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for bname, b_sh, b_cl in BREAKEVEN_BASELINES:
            def _fmt(d: dict[str, Any] | None) -> str:
                if not d or d.get("breakeven_classes") is None:
                    return "never"
                return f"{d['breakeven_classes']:,}"
            md.append(
                f"| {bname} | {b_sh:.1f} | {b_cl:.1f} | "
                f"{_fmt(be['arms'].get('s14_lasq_full', {}).get(bname))} | "
                f"{_fmt(be['arms'].get('s14_lasq_16k', {}).get(bname))} | "
                f"{_fmt(be['arms'].get('s14_pca_fp16', {}).get(bname))} | "
                f"{_fmt(be['dinov2_b_64k_ref'].get(bname))} |"
            )
        md.append("")

    if "paired_stats" in summary:
        for fam, res in summary["paired_stats"].items():
            md += [
                f"## Paired Wilcoxon + Holm + 10k Bootstrap (`{fam}`, ±0.50 pp margin)",
                "| Contrast | $\\Delta$ (pp) | 95% CI | Won | Holm $p$ | Verdict |",
                "|---|---:|---|---:|---:|---|",
            ]
            for k, st in res.items():
                md.append(
                    f"| `{k}` | {st['delta_pp']:+.2f} | [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] | "
                    f"{st['won']}/{st['total']} | {st['p_holm']:.4f} | {st['verdict']} |"
                )
            md.append("")

    # Ready-to-paste LaTeX rows
    md += ["## Ready-to-Paste LaTeX Table Rows", "```latex"]
    for tr in tracks:
        if not summary["means"].get(tr):
            continue
        md.append(f"% --- {tr} ---")
        for arm in arm_order_by_track[tr]:
            if arm not in summary["means"][tr]:
                continue
            e = summary["means"][tr][arm]
            cols_s = f"{e['cols_scale0']:.0f}/{e['cols_scale1']:.0f}" if "cols_scale1" in e else f"{e['cols_scale0']:.0f}"
            md.append(
                f"{_latex_escape(arm)} & {e['kib']:.1f} & {cols_s} & "
                f"{e['aupro_05_pct']:.2f} & {e['aupro_30_pct']:.2f} & "
                f"{e['pixel_ap_pct']:.2f} & {e['image_auroc_pct']:.2f} & {e['build_energy_ratio']:.2f}$\\times$ \\\\"
            )
    md.append("```")

    md_text = "\n".join(md) + "\n"
    (out_dir / "summary.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)

    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(out_dir)))
    print(f"DONE! Saved {out_zip} ({out_zip.stat().st_size / 1024:.1f} KiB)", flush=True)
    return summary


# ==============================================================================
# Fast CPU Self-Test (zero downloads, tests ALL arms of Tracks 1/2/3 + zip output)
# ==============================================================================
def _synthetic_spectra(dims: list[int], k_targets: list[int], seed: int) -> tuple[list, list[torch.Tensor]]:
    from experiments.streaming_pca import OnlineCovAccumulator

    rng = np.random.default_rng(seed)
    spectra, covs = [], []
    for d, k_t in zip(dims, k_targets):
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        idx = np.arange(1, d + 1, dtype=np.float64)
        lo, hi = 0.05, 2.5
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            lam = idx ** (-mid)
            if float(np.sum(lam[:k_t]) / np.sum(lam)) < 0.99:
                lo = mid
            else:
                hi = mid
        std = np.sqrt((idx ** (-0.5 * (lo + hi))) * 10.0)
        z = (rng.standard_normal((max(256, d + 128), d)) * std[None, :]) @ q.T
        acc = OnlineCovAccumulator(d, device=torch.device("cpu"))
        acc.update(torch.from_numpy(z.astype(np.float32)).unsqueeze(0))
        sp, cov = acc.finalize(ev_threshold=0.99)
        spectra.append(sp)
        covs.append(cov)
    return spectra, covs


def run_self_test(repo_dir_override: Path | None, out_dir_arg: str, out_zip_arg: str) -> int:
    t0 = perf_counter()
    ensure_deps_and_repo(repo_dir_override, install_deps=False)
    from lasq_ad.scoring import score_multiscale_bank

    print("=== Running Tier 5 Real-IAD Follow-Up CPU Self-Test ===", flush=True)
    device = torch.device("cpu")
    dct_cache: dict[int, torch.Tensor] = {}

    # 1. Exact-dimension bank build + budget + Prop-1 verification for EVERY arm of ALL 3 tracks
    print("[1/3] Checking exact-dimension budgets & Prop-1 across ALL 25 arms (D=384, 768, 1536) ...", flush=True)

    # Track 1 (D=384, 2 scales)
    sp_s, cv_s = _synthetic_spectra([384, 384], [260, 240], seed=101)
    banks_s, metas_s = build_s14_banks(sp_s, cv_s, device)
    for spec in S14_ARMS:
        m = metas_s[spec["arm"]]
        if spec["budget_kib"] is not None and spec["recipe"] != "FP32_ORACLE":
            cap_b = int(round(float(spec["budget_kib"]) * 1024))
            assert m["raw_bytes"] <= cap_b, f"{spec['arm']}: {m['raw_bytes']} > {cap_b}"
        print(f"  [T1] {spec['arm']:22s} | {m['raw_bytes']/1024:6.2f} KiB | cols={m['cols_per_scale']} | ratio={m['build_energy_ratio']:.2f}x", flush=True)

    # Track 2 (D=768, 2 scales)
    sp_b, cv_b = _synthetic_spectra([768, 768], [580, 550], seed=202)
    b14_cols: dict[str, list[int]] = {}
    for spec in B14_ARMS:
        _, m = build_loaded_bank_tier5(sp_b, cv_b, spec, device, dct_cache, scale_weights=(0.4, 0.6))
        cap_b = int(round(float(spec["budget_kib"]) * 1024))
        assert m["raw_bytes"] <= cap_b, f"{spec['arm']}: {m['raw_bytes']} > {cap_b}"
        assert m["prop1_bound_holds"] == 1, f"Prop 1 failed in {spec['arm']}"
        b14_cols[spec["arm"]] = m["cols_per_scale"]
        print(f"  [T2] {spec['arm']:24s} | {m['raw_bytes']/1024:6.2f} KiB | cols={m['cols_per_scale']} | ratio={m['build_energy_ratio']:.2f}x | obj={m['obj_h_gamma']:.3f}", flush=True)
    # Verify Group-64 accounts for +22 B/col overhead by having strictly fewer cols than peak RTN
    assert b14_cols["b14_b4_rtn_group64_16k"][0] < b14_cols["b14_b4_gptq_16k"][0]
    assert b14_cols["b14_b4_rtn_group64_64k"][0] < b14_cols["b14_b4_gptq_64k"][0]

    # Track 3 (D=1536, 1 scale)
    sp_g, cv_g = _synthetic_spectra([1536], [1000], seed=303)
    for spec in VITG_ARMS:
        _, m = build_loaded_bank_tier5(sp_g, cv_g, spec, device, dct_cache, scale_weights=(1.0,))
        if spec["solver"] != "fp32_oracle":
            cap_b = int(round(float(spec["budget_kib"]) * 1024))
            assert m["raw_bytes"] <= cap_b, f"{spec['arm']}: {m['raw_bytes']} > {cap_b}"
        assert m["prop1_bound_holds"] == 1, f"Prop 1 failed in {spec['arm']}"
        print(f"  [T3] {spec['arm']:22s} | {m['raw_bytes']/1024:6.2f} KiB | cols={m['cols_per_scale']} | ratio={m['build_energy_ratio']:.2f}x", flush=True)

    # 2. Verify StreamingFP16HistEvaluator accuracy vs direct evaluate_predictions on synthetic maps
    print("[2/3] Verifying StreamingFP16HistEvaluator + end-to-end 5-class pipeline ...", flush=True)
    from lasq_ad.metrics import evaluate_predictions

    rng = np.random.default_rng(7)
    n_test = 12
    labels = np.array([0] * 4 + [1] * 8, dtype=np.int64)
    masks = np.zeros((n_test, 32, 32), dtype=bool)
    for i in range(4, 11):
        masks[i, 10:16, 12:18] = True
    # Leave index 11 anomalous with empty mask to verify `valid_loc` filtering!
    t_img0 = torch.randn(n_test, 16, 384)
    t_img1 = torch.randn(n_test, 16, 384)
    for i in range(4, 11):
        t_img0[i, 5:7] += 3.0
        t_img1[i, 5:7] += 3.0

    # Compare streaming hist vs direct evaluate_predictions on `s14_lasq_full`
    sc_ref, mp_ref = score_multiscale_bank([t_img0, t_img1], banks_s["s14_lasq_full"], device, out_size=(32, 32))
    mp16_ref = mp_ref.clamp(min=-65000.0, max=65000.0).to(torch.float16)
    valid_ok = ~((labels == 1) & (~masks.reshape(n_test, -1).any(axis=1)))
    direct_ev = evaluate_predictions(labels[valid_ok], masks[valid_ok], sc_ref.numpy()[valid_ok], mp16_ref.float()[valid_ok], device)
    hist_ev = StreamingFP16HistEvaluator(labels, masks, ["s14_lasq_full"])
    for a, b in ((0, 5), (5, 12)):
        hist_ev.update_chunk(a, b, {"s14_lasq_full": sc_ref.numpy()[a:b]}, {"s14_lasq_full": mp16_ref.numpy()[a:b]})
    h_res = hist_ev.finalize_arm("s14_lasq_full")
    assert h_res["n_anom_without_mask"] == 1, f"Expected 1 dropped empty-mask anomaly, got {h_res['n_anom_without_mask']}"
    diff_pro = abs(h_res["aupro_05"] - float(direct_ev["aupro_05"]))
    diff_ap = abs(h_res["pixel_ap"] - float(direct_ev["pixel_ap"]))
    diff_auc = abs(h_res["pixel_auroc"] - float(direct_ev["pixel_auroc"]))
    assert diff_pro < 1e-4 and diff_ap < 1e-4 and diff_auc < 1e-4, f"Hist mismatch: d_pro={diff_pro}, d_ap={diff_ap}, d_auc={diff_auc}"
    print(f"  [OK] Hist vs exact reference: |dAUPRO@5|={diff_pro:.2e}, |dAP|={diff_ap:.2e}, |dPAUC|={diff_auc:.2e} (dropped={h_res['n_anom_without_mask']})", flush=True)

    # 3. Build 5 synthetic class checkpoints for ALL 3 tracks -> test build_outputs + .zip
    tmp_ctx = None
    if out_dir_arg:
        test_out = Path(out_dir_arg)
        test_zip = Path(out_zip_arg) if out_zip_arg else test_out.with_suffix(".zip")
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="tier5_realiad_selftest_")
        test_out = Path(tmp_ctx.name) / "tier5_realiad_followup"
        test_zip = Path(tmp_ctx.name) / "tier5_realiad_followup.zip"

    try:
        synth_cats = ["audiojack", "bottle_cap", "eraser", "pcb", "tape"]
        for ci, cat in enumerate(synth_cats):
            for tr, arm_specs, sh_mib in (
                (TRACK_DINOV2_S, S14_ARMS, DINOV2_S_SHARED_MIB),
                (TRACK_DINOV2_B, B14_ARMS, DINOV2_B_SHARED_MIB),
                (TRACK_VITG_RTN64, VITG_ARMS, 1573.2),
            ):
                rows = []
                for ai, sp in enumerate(arm_specs):
                    fake_kib = 37.0 if sp["arm"] == "s14_lasq_full" else (float(sp["budget_kib"]) if sp["budget_kib"] else 120.0)
                    fake_ev = {
                        "aupro_05": 0.75 + 0.01 * ci + 0.005 * ai,
                        "aupro_30": 0.90 + 0.005 * ci,
                        "small_aupro_05": 0.65,
                        "pixel_ap": 0.35 + 0.01 * ai,
                        "pixel_auroc": 0.96,
                        "image_auroc": 0.85,
                        "n_anom_without_mask": 0,
                    }
                    fake_meta = {
                        "raw_bytes": int(round(fake_kib * 1024)),
                        "cols_per_scale": [16] if tr == TRACK_VITG_RTN64 else [16, 16],
                        "k_top_per_scale": [900] if tr == TRACK_VITG_RTN64 else [260, 240],
                        "sides": "minor" if tr == TRACK_VITG_RTN64 else "minor+minor",
                        "adaptive_sides": "minor" if tr == TRACK_VITG_RTN64 else "minor+minor",
                        "obj_h_gamma": 0.123,
                        "obj_h_raw": 0.100,
                        "build_energy_ratio": 1.25,
                        "delta_spec_norm": 0.15,
                        "sigma_min_uhat": 0.90,
                        "orthonorm_fro_err": 1e-6,
                        "prop1_delta_lt_1": 1,
                        "prop1_bound_holds": 1,
                        "mean_clip_alpha": 0.92,
                        "encode_ms": 12.3,
                        "load_ms": 4.5,
                    }
                    rows.append(_make_row(
                        track=tr, cls=cat, spec=sp, meta=fake_meta, ev=fake_ev,
                        shared_mib=sh_mib, n_train=20, n_test=12,
                    ))
                atomic_write_json(
                    _checkpoint_path(test_out, tr, cat),
                    {"track": tr, "category": cat, "shared_mib": sh_mib, "elapsed_s": 0.1, "rows": rows},
                )

        print("[3/3] Building per_class.csv, summary.json, summary.md, and .zip ...", flush=True)
        build_outputs(
            test_out, test_zip, synth_cats, list(ALL_TRACKS),
            smoke_test=False, self_test=True,
            elapsed_min=(perf_counter() - t0) / 60.0, mode="cpu_self_test",
        )
        assert (test_out / "per_class.csv").is_file()
        assert (test_out / "summary.json").is_file()
        assert (test_out / "summary.md").is_file()
        assert test_zip.is_file()
        with zipfile.ZipFile(test_zip, "r") as zf:
            names = set(zf.namelist())
        assert {"per_class.csv", "summary.json", "summary.md"}.issubset(names)
        assert any(n.startswith("checkpoints/") for n in names)
        print(f"=== SELF-TEST PASSED in {perf_counter() - t0:.2f}s ({len(names)} files in zip) ===", flush=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


# ==============================================================================
# CLI & Main Orchestration (Auto T4 x2 Parallel + T4 x1 / CPU Fallback)
# ==============================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tier 5 Real-IAD Follow-Up: DINOv2-S, DINOv2-B (strong RTN/bits), ViT-g.")
    ap.add_argument("--run-dinov2-s", action=argparse.BooleanOptionalAction, default=True, help="Track 1: DINOv2-S/14 (default: ON)")
    ap.add_argument("--run-dinov2-b", action=argparse.BooleanOptionalAction, default=True, help="Track 2: DINOv2-B/14 (default: ON)")
    ap.add_argument("--run-vitg-rtn64", action=argparse.BooleanOptionalAction, default=False, help="Track 3: DINOv2-G/14 672px (default: OFF)")
    ap.add_argument("--categories", type=str, default="", help="Comma-separated Real-IAD subset (default: all 30)")
    ap.add_argument("--shard", type=str, default="", help="Optional shard k/n, e.g. 0/2 or 1/2")
    ap.add_argument("--gpu", type=int, default=-1)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="Run eraser only")
    ap.add_argument("--self-test", action="store_true", help="Fast CPU synthetic test of all 3 tracks (<15s)")
    ap.add_argument("--repo-dir", type=str, default="", help="Optional local lasq-ad path")
    ap.add_argument("--out-dir", type=str, default="", help="Optional output directory override")
    ap.add_argument("--out-zip", type=str, default="", help="Optional output zip override")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--vitg-batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--no-resume", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    repo_override = Path(args.repo_dir) if args.repo_dir.strip() else None

    if args.self_test:
        return run_self_test(repo_override, args.out_dir, args.out_zip)

    tracks: list[str] = []
    if args.run_dinov2_s:
        tracks.append(TRACK_DINOV2_S)
    if args.run_dinov2_b:
        tracks.append(TRACK_DINOV2_B)
    if args.run_vitg_rtn64:
        tracks.append(TRACK_VITG_RTN64)
    if not tracks:
        raise ValueError("No tracks enabled! Enable at least one of --run-dinov2-s, --run-dinov2-b, --run-vitg-rtn64.")

    out_dir = Path(args.out_dir) if args.out_dir.strip() else DEFAULT_OUT_DIR
    out_zip = Path(args.out_zip) if args.out_zip.strip() else (out_dir.with_suffix(".zip") if args.out_dir.strip() else DEFAULT_OUT_ZIP)

    t_start = perf_counter()
    ensure_deps_and_repo(repo_override)

    from experiments.datasets.realiad import REALIAD_CATEGORIES, ensure_realiad_jsons

    if args.smoke_test:
        cats = ["eraser"]
    elif args.categories.strip():
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    else:
        cats = list(REALIAD_CATEGORIES)

    if args.shard.strip():
        k_str, n_str = args.shard.split("/")
        k_idx, n_sh = int(k_str), int(n_str)
        cats = [c for i, c in enumerate(cats) if i % n_sh == k_idx]

    if args.worker:
        run_worker(
            cats, tracks, args.gpu,
            out_dir=out_dir,
            batch_size=args.batch_size,
            vitg_batch_size=args.vitg_batch_size,
            workers=args.workers,
            chunk_size=args.chunk_size,
            no_resume=args.no_resume,
        )
        return 0

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    out_dir.mkdir(parents=True, exist_ok=True)
    local_root = find_realiad_local()
    hf_token = get_hf_token()
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    ensure_realiad_jsons(WORK_TMP / "shared_jsons", local_root=local_root, hf_token=hf_token)

    if n_gpus >= 2 and len(cats) >= 2:
        mode = f"parallel_t4x2 ({n_gpus} GPUs, {len(cats)} classes)"
        prewarm_models(tracks)
        cats_g0 = cats[0::2]
        cats_g1 = cats[1::2]
        base_cmd = [
            sys.executable, str(Path(__file__).resolve()), "--worker",
            "--batch-size", str(args.batch_size),
            "--vitg-batch-size", str(args.vitg_batch_size),
            "--workers", str(args.workers),
            "--chunk-size", str(args.chunk_size),
            "--out-dir", str(out_dir),
        ]
        base_cmd.append("--run-dinov2-s" if args.run_dinov2_s else "--no-run-dinov2-s")
        base_cmd.append("--run-dinov2-b" if args.run_dinov2_b else "--no-run-dinov2-b")
        base_cmd.append("--run-vitg-rtn64" if args.run_vitg_rtn64 else "--no-run-vitg-rtn64")
        if args.no_resume:
            base_cmd.append("--no-resume")
        if args.repo_dir.strip():
            base_cmd += ["--repo-dir", args.repo_dir.strip()]

        p0 = subprocess.Popen(base_cmd + ["--gpu", "0", "--categories", ",".join(cats_g0)])
        p1 = subprocess.Popen(base_cmd + ["--gpu", "1", "--categories", ",".join(cats_g1)])
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Worker failed: gpu0={rc0}, gpu1={rc1}")
    else:
        mode = "sequential_single_gpu" if n_gpus == 1 else "sequential_cpu"
        run_worker(
            cats, tracks, 0 if n_gpus == 1 else -1,
            out_dir=out_dir,
            batch_size=args.batch_size,
            vitg_batch_size=args.vitg_batch_size,
            workers=args.workers,
            chunk_size=args.chunk_size,
            no_resume=args.no_resume,
        )

    build_outputs(
        out_dir, out_zip, cats, tracks,
        smoke_test=args.smoke_test, self_test=False,
        elapsed_min=(perf_counter() - t_start) / 60.0, mode=mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
