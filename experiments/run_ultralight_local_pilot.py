r"""
Two-Stage Ultra-Lightweight Backbone + Simple Local Subspace AD Pilot Runner & 15-SOTA Comparator.

Stages:
  1. ``--stage screen``    : 7 ultra-lightweight backbones (5.5M-28.7M) x 3 block modes
                             (``mid``, ``mid_late``, ``coarse_late_fine_mid``) x 22 arms
                             (Global, Shared-K/W, Local 4/3/2-bit 64..1024 KiB + full + FP32)
                             at grid-synced Low+Hi (392+784 / 448+896) on Pilot-6 (~25 min T4x2).
  2. ``--stage res_sweep`` : 4 grid-synced resolution levels (Low/Mid/Hi/Ultra: 392/448 -> 896/1024)
                             -> 8 combinations (``1s_low``, ``1s_mid``, ``2s_low_mid``, ``2s_low_hi``,
                             ``2s_mid_hi``, ``3s_triad``, ``1s_ultra``, ``2s_low_ultra``) across
                             12 core arms (~25 min T4x2, streaming FP16 memmaps < 5 GiB RAM).
  3. ``--stage bench_hw``  : Real GPU (FP16 ms/img, peak VRAM MiB) + CPU-4T (FP32 ms/img, RSS MiB)
                             benchmark across every (backbone, resolution level).
  4. ``--smoke-test``      : Fast synthetic CPU end-to-end verification (< 5s, zero network)
                             testing ``screen``, ``res_sweep``, and 15-SOTA leaderboard generation.

Outputs (written to ``--out-dir``):
  - ``per_class.csv``         : Per-class metrics + exact byte accounting + Prop. 1 telemetry.
  - ``sota_leaderboard.csv``  : Unified ranking of our top arms alongside 15 locked SOTA baselines.
  - ``summary.json``          : Structured summary, W/T/L head-to-head, Multi-SKU footprint, parity.
  - ``summary.md``            : Human-readable report (Leaderboard, Hard/Med/Easy, Multi-SKU,
                                Spectrum k_top/D audit, 4/3/2-bit Prop. 1, Parity, Hardware).
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter
import traceback
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lasq_ad.features import (
    LIGHTWEIGHT_BACKBONES,
    RES_LEVEL_NAMES,
    _iter_batches,
    extract_multiblock_views,
    load_lightweight_encoder,
)
from lasq_ad.metrics import ExtendedLocalization, evaluate_predictions
from lasq_ad.simple_local import (
    SimpleCholeskyCache,
    encode_local_bank,
    encode_shared_bank,
    fit_simple_local_from_memmap,
    fit_simple_local_scale,
    score_simple_local_bank,
)

IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path("/content")
DEFAULT_OUT_DIR = WORK_ROOT / "ultralight_local_pilot"
DEFAULT_TMP_DIR = Path(tempfile.gettempdir()) / "sc203_ultralight_tmp"

# ==============================================================================
# 1. Pilot Presets, SOTA Metadata, & Arm Catalogs
# ==============================================================================
PILOT6_CLASSES: tuple[tuple[str, str], ...] = (
    ("mvtec_ad", "cable"),
    ("mvtec_ad", "screw"),
    ("mvtec_ad", "carpet"),
    ("visa", "pcb3"),
    ("visa", "chewinggum"),
    ("visa", "cashew"),
)

PILOT8_CLASSES: tuple[tuple[str, str], ...] = PILOT6_CLASSES + (
    ("mvtec_ad", "transistor"),
    ("visa", "pcb4"),
)

CLASS_DIFFICULTY_TIER: dict[tuple[str, str], str] = {
    ("mvtec_ad", "cable"): "Hard-2",
    ("visa", "pcb3"): "Hard-2",
    ("mvtec_ad", "screw"): "Med-2",
    ("visa", "chewinggum"): "Med-2",
    ("mvtec_ad", "carpet"): "Easy-2",
    ("visa", "cashew"): "Easy-2",
    ("mvtec_ad", "transistor"): "Hard-Extra",
    ("visa", "pcb4"): "Hard-Extra",
}

# Approximate total images (train + test) for balanced 2-GPU LPT scheduling across all 27 Dev-27 classes
IMG_WEIGHTS: dict[tuple[str, str], int] = {
    # MVTec AD (15 classes)
    ("mvtec_ad", "bottle"): 292,
    ("mvtec_ad", "cable"): 374,
    ("mvtec_ad", "capsule"): 351,
    ("mvtec_ad", "carpet"): 397,
    ("mvtec_ad", "grid"): 342,
    ("mvtec_ad", "hazelnut"): 480,
    ("mvtec_ad", "leather"): 369,
    ("mvtec_ad", "metal_nut"): 335,
    ("mvtec_ad", "pill"): 434,
    ("mvtec_ad", "screw"): 480,
    ("mvtec_ad", "tile"): 347,
    ("mvtec_ad", "toothbrush"): 200,
    ("mvtec_ad", "transistor"): 313,
    ("mvtec_ad", "wood"): 326,
    ("mvtec_ad", "zipper"): 391,
    # VisA (12 classes)
    ("visa", "candle"): 1100,
    ("visa", "capsules"): 702,
    ("visa", "cashew"): 600,
    ("visa", "chewinggum"): 603,
    ("visa", "fryum"): 600,
    ("visa", "macaroni1"): 1100,
    ("visa", "macaroni2"): 1100,
    ("visa", "pcb1"): 1104,
    ("visa", "pcb2"): 1101,
    ("visa", "pcb3"): 1106,
    ("visa", "pcb4"): 1105,
    ("visa", "pipe_fryum"): 600,
    # MVTec AD 2 public (8 classes, train/good + test_public)
    ("mvtec_ad2", "can"): 580,
    ("mvtec_ad2", "fabric"): 540,
    ("mvtec_ad2", "fruit_jelly"): 340,
    ("mvtec_ad2", "rice"): 440,
    ("mvtec_ad2", "sheet_metal"): 280,
    ("mvtec_ad2", "vial"): 430,
    ("mvtec_ad2", "wallplugs"): 440,
    ("mvtec_ad2", "walnuts"): 390,
}

# Locked MVTec AD 2 public baselines (DINOv2-B/14, shared=124.58 MiB) from
# data/holdouts/stage4_ad2_public.csv and data/external/stage8_external_frozen_table8.csv
AD2_LOCKED_BASELINES: tuple[dict[str, Any], ...] = (
    {"method_id": "ad2_full_mahalanobis_lw", "source_csv": "external", "arm": "full_mahalanobis_lw", "budget": "full_1156k",
     "label": "Full Mahalanobis LW (DINOv2-B)", "category": "Locked AD2 (FP32)", "train_free": "Yes", "shared_mib": 124.58},
    {"method_id": "ad2_single_784_s2_64k", "source_csv": "external", "arm": "single_784_S2", "budget": "64k",
     "label": "Single-784 Comp-GPTQ4 64K (DINOv2-B)", "category": "Locked AD2 (64K)", "train_free": "Yes", "shared_mib": 124.58},
    {"method_id": "ad2_top_fp16_full", "source_csv": "stage4", "model": "top_fp16_full",
     "label": "PCA-FP16 Full (DINOv2-B)", "category": "Locked AD2 (FP16)", "train_free": "Yes", "shared_mib": 124.58},
    {"method_id": "ad2_comp_int8_full", "source_csv": "stage4", "model": "adaptive_int8_full",
     "label": "Comp-INT8 Full (DINOv2-B)", "category": "Locked AD2 (INT8)", "train_free": "Yes", "shared_mib": 124.58},
    {"method_id": "ad2_s2_gptq4_256k", "source_csv": "external", "arm": "S2_gptq_int4", "budget": "256k",
     "label": "Comp-LDCT-GPTQ4 256K (DINOv2-B)", "category": "Main Paper", "train_free": "Yes", "shared_mib": 124.58},
    {"method_id": "ad2_bplus_int8_256k", "source_csv": "external", "arm": "Bplus_int8", "budget": "256k",
     "label": "Comp-INT8 256K (DINOv2-B)", "category": "Main Paper", "train_free": "Yes", "shared_mib": 124.58},
    {"method_id": "ad2_rp_pca_256k", "source_csv": "external", "arm": "rp_pca_fp16", "budget": "256k",
     "label": "RP-PCA FP16 256K (DINOv2-B)", "category": "Locked AD2 (Base)", "train_free": "Yes", "shared_mib": 124.58},
    {"method_id": "ad2_s2_gptq4_64k", "source_csv": "external", "arm": "S2_gptq_int4", "budget": "64k",
     "label": "Comp-LDCT-GPTQ4 64K (DINOv2-B)", "category": "Main Paper", "train_free": "Yes", "shared_mib": 124.58},
    {"method_id": "ad2_coreset_int8_256k", "source_csv": "external", "arm": "coreset_int8", "budget": "256k",
     "label": "Coreset-INT8 256K (DINOv2-B)", "category": "Locked AD2 (Base)", "train_free": "Yes", "shared_mib": 124.58},
    {"method_id": "ad2_coreset_pq_256k", "source_csv": "external", "arm": "coreset_pq_K64", "budget": "256k",
     "label": "Coreset-PQ K64 256K (DINOv2-B)", "category": "Locked AD2 (Base)", "train_free": "Yes", "shared_mib": 124.58},
)

# Canonical 15 locked SOTA baselines from data/sota_lowmem/sota_lowmem_per_class.csv
SOTA_METHOD_META: dict[str, dict[str, Any]] = {
    "local_subspace_b":    {"label": "LocalSubspaceAD-B",       "category": "Heavy SOTA",      "train_free": "Yes"},
    "subspacead_g":        {"label": "SubspaceAD-G",            "category": "Heavy SOTA",      "train_free": "Yes"},
    "ours_bplus_256k":     {"label": "Comp-INT8 (256 KiB)",     "category": "Main Paper",      "train_free": "Yes"},
    "ours_s2_64k":         {"label": "Comp-LDCT-GPTQ4 (64 KiB)","category": "Main Paper",      "train_free": "Yes"},
    "rad":                 {"label": "RAD",                     "category": "Heavy SOTA",      "train_free": "Yes"},
    "procon":              {"label": "ProCon",                  "category": "Heavy SOTA",      "train_free": "No"},
    "adit_small":          {"label": "ADiT-S",                  "category": "Supervised-init", "train_free": "No"},
    "adit_base":           {"label": "ADiT-B",                  "category": "Supervised-init", "train_free": "No"},
    "anomalydino_s":       {"label": "AnomalyDINO-S",           "category": "Memory SOTA",     "train_free": "Yes"},
    "stfpm_mbv2_official": {"label": "STFPM-MobileNetV2",       "category": "Edge SOTA",       "train_free": "No"},
    "patchcore_wrn50_1pct":{"label": "PatchCore WRN50 1%",      "category": "Memory SOTA",     "train_free": "Yes"},
    "patchcore_edge":      {"label": "PatchCore-Edge",          "category": "Edge SOTA",       "train_free": "Yes"},
    "padim_edge":          {"label": "PaDiM-Edge",              "category": "Edge SOTA",       "train_free": "Yes"},
    "patchcore_lite_paper":{"label": "PatchCore-Lite",          "category": "Ultra-Edge",      "train_free": "Yes"},
    "padim_lite":          {"label": "PaDiM-Lite",              "category": "Ultra-Edge",      "train_free": "Yes"},
}

SCREEN_BLOCK_MODES: dict[str, tuple[str, str]] = {
    "mid": ("mid", "mid"),
    "mid_late": ("mid_late", "mid_late"),
    "coarse_late_fine_mid": ("late", "mid"),
}

RES_COMBOS: dict[str, tuple[int, ...]] = {
    "1s_low": (0,),
    "1s_mid": (1,),
    "2s_low_mid": (0, 1),
    "2s_low_hi": (0, 2),
    "2s_mid_hi": (1, 2),
    "3s_triad": (0, 1, 2),
    "1s_ultra": (3,),
    "2s_low_ultra": (0, 3),
}

DEFAULT_SCREEN_BACKBONES: tuple[str, ...] = tuple(
    k for k, v in LIGHTWEIGHT_BACKBONES.items() if v.get("default_screen", False)
)
DEFAULT_RES_SWEEP_BACKBONES: tuple[str, ...] = (
    "dinov3_sp16",
    "dinov3_s16",
    "dinov2_s14",
)
DEFAULT_REFINE_BACKBONES: tuple[str, ...] = (
    "dinov3_sp16",
    "dinov3_s16",
)
DEFAULT_DEV27_FINAL_BACKBONES: tuple[str, ...] = (
    "dinov3_sp16",
    "dinov3_s16",
)
DEFAULT_AD2_PUBLIC_BACKBONES: tuple[str, ...] = (
    "dinov3_sp16",
    "dinov3_s16",
    "dinov2_s14",
)
REFINE_LEVEL_INDICES: tuple[int, int] = (1, 2)  # mid (640/518) and hi (896/784)
REFINE_COMBOS: dict[str, tuple[int, ...]] = {
    "1s_mid": (0,),
    "2s_mid_hi": (0, 1),
}

PER_CLASS_CSV_COLS: list[str] = [
    "stage", "backbone", "block_mode", "res_combo", "res_px",
    "dataset", "cls", "tier", "arm", "family", "k", "bits", "budget_kib",
    "side_mode", "combine", "cluster_norm", "rank_policy", "ms_layout",
    "shared_mib", "raw_bytes", "kib",
    "cols_per_scale", "k_top_frac", "n_top_clusters",
    "aupro_05_pct", "aupro_30_pct", "small_aupro_05_pct",
    "pixel_ap_pct", "pixel_auroc_pct", "image_auroc_pct",
    "delta_spec_norm", "prop1_delta_lt_1_frac", "prop1_bound_pass_frac",
    "build_energy_ratio", "encode_ms", "load_ms", "score_ms",
    "n_train", "n_test",
]


def _make_arm(
    arm: str,
    family: str,
    k: int,
    bits: int,
    budget_kib: float | None,
    *,
    side_mode: str = "minor",
    weighted: bool = False,
    combine: str = "min",
    fusion: str | None = None,
    cluster_norm: str | None = None,
    rank_policy: str = "per_cluster",
    ms_layout: str = "hybrid",
    score_mode: str = "residual",
    ppca_damp: float = 0.01,
    bound_beta: float = 0.25,
    top_k_gate: int = 2,
    multiscale_only: bool = False,
    single_scale_only: bool = False,
) -> dict[str, Any]:
    if fusion is None:
        # Global and PPCA modes use fuse_raw (PPCA is already normalized to O(1)); Local residual uses fuse_divm
        fusion = "fuse_raw" if (family == "global" or score_mode in ("ppca_nll", "ppca_maha", "ppca_specw", "ppca_specw_nll")) else "fuse_divm"
    if cluster_norm is None:
        # Global keeps raw norm for exact main-paper parity; Local uses div_m to eliminate variable-m_c bias
        cluster_norm = "none" if family in ("global", "shared") else "div_m"
    return {
        "arm": arm,
        "family": family,
        "k": int(k),
        "bits": int(bits),
        "budget_kib": budget_kib,
        "side_mode": side_mode,
        "weighted": weighted,
        "combine": combine,
        "fusion": fusion,
        "cluster_norm": cluster_norm,
        "rank_policy": rank_policy,
        "ms_layout": ms_layout,
        "score_mode": score_mode,
        "ppca_damp": float(ppca_damp),
        "bound_beta": float(bound_beta),
        "top_k_gate": int(top_k_gate),
        "multiscale_only": bool(multiscale_only),
        "single_scale_only": bool(single_scale_only),
    }


def make_screen_arms() -> list[dict[str, Any]]:
    """Compact 22-arm suite covering Global, Shared-K/W, Local 4/3/2-bit (strictly minor complement, div_m/uniform_min)."""
    _a = _make_arm
    return [
        # Global (2, strictly minor complement)
        _a("glob_comp_64k",        "global",   1,  4, 64.0),
        _a("glob_fp32_full",       "global",   1, 32, None),
        # Shared-K / Shared-W (4)
        _a("shared_k8_64k",        "shared",   8,  4, 64.0,   weighted=False),
        _a("shared_k16_64k",       "shared",  16,  4, 64.0,   weighted=False),
        _a("shared_w_k16_128k",    "shared",  16,  4, 128.0,  weighted=True),
        _a("shared_w_k32_256k",    "shared",  32,  4, 256.0,  weighted=True),
        # Local 4-bit budgeted (7: per-cluster div_m + uniform_min batched)
        _a("loc_k4_b4_64k",        "local",    4,  4, 64.0),
        _a("loc_k4_b4_128k",       "local",    4,  4, 128.0),
        _a("loc_k8_b4_256k",       "local",    8,  4, 256.0),
        _a("loc_k8_b4_256k_unif",  "local",    8,  4, 256.0,  rank_policy="uniform_min"),
        _a("loc_k16_b4_512k",      "local",   16,  4, 512.0),
        _a("loc_k32_b4_1024k",     "local",   32,  4, 1024.0),
        _a("loc_k32_b4_1024k_unif","local",   32,  4, 1024.0, rank_policy="uniform_min"),
        # Local 3/2-bit GPTQ (4)
        _a("loc_k4_b3_64k",        "local",    4,  3, 64.0),
        _a("loc_k8_b2_64k",        "local",    8,  2, 64.0),
        _a("loc_k16_b3_256k",      "local",   16,  3, 256.0),
        _a("loc_k32_b2_512k",      "local",   32,  2, 512.0),
        # Soft, Full-Complement 4-bit, & FP32 Ceilings (5)
        _a("loc_k8_b4_256k_soft",  "local",    8,  4, 256.0,  combine="soft"),
        _a("loc_k16_b4_full",      "local",   16,  4, None),
        _a("loc_k32_b4_full",      "local",   32,  4, None),
        _a("loc_k8_fp32_full",     "local",    8, 32, None),
        _a("loc_k32_fp32_full",    "local",   32, 32, None),
    ]


def make_res_sweep_arms() -> list[dict[str, Any]]:
    """Core 12-arm suite evaluated across all 8 resolution combinations in Stage 2."""
    keep = {
        "glob_comp_64k",
        "glob_fp32_full",
        "shared_k16_64k",
        "shared_w_k16_128k",
        "loc_k4_b4_64k",
        "loc_k8_b2_64k",
        "loc_k8_b4_256k",
        "loc_k16_b3_256k",
        "loc_k16_b4_512k",
        "loc_k32_b4_1024k",
        "loc_k32_b4_full",
        "loc_k32_fp32_full",
    }
    return [a for a in make_screen_arms() if a["arm"] in keep]


def make_refine_local_arms() -> list[dict[str, Any]]:
    """Focused 20-arm ablation for --stage refine_local: A/B Fix #1 (raw vs div_m vs uniform_min vs div_energy) + Dual-Local."""
    _a = _make_arm
    return [
        # Global anchor
        _a("glob_comp_64k",          "global",  1,  4, 64.0),
        # Tight budgets (64K / 128K / 256K 3-bit) with div_m fix
        _a("loc_k4_b4_64k_divm",     "local",   4,  4, 64.0,   cluster_norm="div_m"),
        _a("loc_k4_b4_128k_divm",    "local",   4,  4, 128.0,  cluster_norm="div_m"),
        _a("loc_k16_b3_256k_divm",   "local",  16,  3, 256.0,  cluster_norm="div_m"),
        # A/B Fix #1 at K=8 (256 KiB): legacy raw vs div_m vs uniform_min vs div_energy
        _a("loc_k8_b4_256k_raw",     "local",   8,  4, 256.0,  cluster_norm="none"),
        _a("loc_k8_b4_256k_divm",    "local",   8,  4, 256.0,  cluster_norm="div_m"),
        _a("loc_k8_b4_256k_unif",    "local",   8,  4, 256.0,  cluster_norm="div_m",      rank_policy="uniform_min"),
        _a("loc_k8_b4_256k_dive",    "local",   8,  4, 256.0,  cluster_norm="div_energy"),
        # A/B Fix #1 at K=16 (512 KiB)
        _a("loc_k16_b4_512k_raw",    "local",  16,  4, 512.0,  cluster_norm="none"),
        _a("loc_k16_b4_512k_divm",   "local",  16,  4, 512.0,  cluster_norm="div_m"),
        _a("loc_k16_b4_512k_unif",   "local",  16,  4, 512.0,  cluster_norm="div_m",      rank_policy="uniform_min"),
        # A/B Fix #1 at K=32 (1024 KiB + FP32 ceiling)
        _a("loc_k32_b4_1024k_raw",   "local",  32,  4, 1024.0, cluster_norm="none"),
        _a("loc_k32_b4_1024k_divm",  "local",  32,  4, 1024.0, cluster_norm="div_m"),
        _a("loc_k32_b4_1024k_unif",  "local",  32,  4, 1024.0, cluster_norm="div_m",      rank_policy="uniform_min"),
        _a("loc_k32_fp32_divm",      "local",  32, 32, None,   cluster_norm="div_m"),
        # Fix #3: Dual-Local multi-scale (evaluated only on 2s_mid_hi)
        _a("loc_k8_b4_256k_dual",    "local",   8,  4, 256.0,  cluster_norm="div_m", ms_layout="dual_half",  multiscale_only=True),
        _a("loc_k16_b4_512k_dual",   "local",  16,  4, 512.0,  cluster_norm="div_m", ms_layout="dual_half",  multiscale_only=True),
        _a("loc_k32_b4_1024k_dual",  "local",  32,  4, 1024.0, cluster_norm="div_m", ms_layout="dual_half",  multiscale_only=True),
        _a("loc_k32_b4_1024k_dualeq","local",  32,  4, 1024.0, cluster_norm="div_m", ms_layout="dual_equal", multiscale_only=True),
        _a("loc_k32_fp32_dual",      "local",  32, 32, None,   cluster_norm="div_m", ms_layout="dual_half",  multiscale_only=True),
    ]


def make_dev27_final_arms() -> list[dict[str, Any]]:
    """Curated 9-arm suite for --stage dev27_final (7 on 2s_mid_hi + 2 on 1s_mid = 9 total evals/class)."""
    _a = _make_arm
    return [
        # 2-scale (2s_mid_hi) arms (7)
        _a("glob_comp_64k",          "global",  1,  4, 64.0,   multiscale_only=True),
        _a("loc_k4_b4_64k_divm",     "local",   4,  4, 64.0,   cluster_norm="div_m", ms_layout="hybrid",     multiscale_only=True),
        _a("loc_k8_b4_256k_dual",    "local",   8,  4, 256.0,  cluster_norm="div_m", ms_layout="dual_half",  multiscale_only=True),
        _a("loc_k16_b4_512k_dual",   "local",  16,  4, 512.0,  cluster_norm="div_m", ms_layout="dual_half",  multiscale_only=True),
        _a("loc_k32_b4_1024k_dual",  "local",  32,  4, 1024.0, cluster_norm="div_m", ms_layout="dual_half",  multiscale_only=True),
        _a("loc_k32_b4_1024k_dualeq","local",  32,  4, 1024.0, cluster_norm="div_m", ms_layout="dual_equal", multiscale_only=True),
        _a("loc_k32_fp32_dual",      "local",  32, 32, None,   cluster_norm="div_m", ms_layout="dual_half",  multiscale_only=True),
        # 1-scale (1s_mid) fast edge anchors (2)
        _a("loc_k32_b4_1024k_divm",  "local",  32,  4, 1024.0, cluster_norm="div_m", single_scale_only=True),
        _a("loc_k16_b3_256k_divm",   "local",  16,  3, 256.0,  cluster_norm="div_m", single_scale_only=True),
    ]


def make_ppca_pilot_arms() -> list[dict[str, Any]]:
    """Focused 18-arm Complement-PPCA & Bounded Local ablation on 2s_mid_hi (for AD2 & Pilot-6)."""
    _a = _make_arm
    return [
        # Locked reference baselines (4)
        _a("glob_comp_64k",            "global",  1,  4, 64.0,   multiscale_only=True),
        _a("loc_k8_b4_256k_dual",      "local",   8,  4, 256.0,  cluster_norm="div_m", ms_layout="dual_half", multiscale_only=True),
        _a("loc_k16_b4_512k_dual",     "local",  16,  4, 512.0,  cluster_norm="div_m", ms_layout="dual_half", multiscale_only=True),
        _a("loc_k32_b4_1024k_dual",    "local",  32,  4, 1024.0, cluster_norm="div_m", ms_layout="dual_half", multiscale_only=True),
        # Global Complement-PPCA at 64 KiB (2)
        _a("glob_ppca_maha_64k",       "global",  1,  4, 64.0,   score_mode="ppca_maha",  multiscale_only=True),
        _a("glob_ppca_specw_64k",      "global",  1,  4, 64.0,   score_mode="ppca_specw", multiscale_only=True),
        # Controlled mechanism ablation at 512 KiB (K=16 dual_half) (6)
        _a("loc_k16_b4_512k_top2",     "local",  16,  4, 512.0,  ms_layout="dual_half", score_mode="top2_divm",    multiscale_only=True),
        _a("loc_k16_b4_512k_bound",    "local",  16,  4, 512.0,  ms_layout="dual_half", score_mode="bounded_divm", bound_beta=0.25, multiscale_only=True),
        _a("loc_k16_b4_512k_ppca_maha","local",  16,  4, 512.0,  ms_layout="dual_half", score_mode="ppca_maha",    combine="min", multiscale_only=True),
        _a("loc_k16_b4_512k_ppca_nll", "local",  16,  4, 512.0,  ms_layout="dual_half", score_mode="ppca_nll",     combine="min", multiscale_only=True),
        _a("loc_k16_b4_512k_ppca_lse", "local",  16,  4, 512.0,  ms_layout="dual_half", score_mode="ppca_nll",     combine="lse", multiscale_only=True),
        _a("loc_k16_b4_512k_ppca_specw","local", 16,  4, 512.0,  ms_layout="dual_half", score_mode="ppca_specw",   combine="min", multiscale_only=True),
        # Budget scaling (256 KiB, 1024 KiB, & FP32 ceiling) (6)
        _a("loc_k8_b4_256k_ppca_maha", "local",   8,  4, 256.0,  ms_layout="dual_half", score_mode="ppca_maha",    combine="min", multiscale_only=True),
        _a("loc_k8_b4_256k_ppca_lse",  "local",   8,  4, 256.0,  ms_layout="dual_half", score_mode="ppca_nll",     combine="lse", multiscale_only=True),
        _a("loc_k32_b4_1024k_ppca_maha","local", 32,  4, 1024.0, ms_layout="dual_half", score_mode="ppca_maha",    combine="min", multiscale_only=True),
        _a("loc_k32_b4_1024k_ppca_lse","local",  32,  4, 1024.0, ms_layout="dual_half", score_mode="ppca_nll",     combine="lse", multiscale_only=True),
        _a("loc_k32_b4_1024k_ppca_specw","local",32,  4, 1024.0, ms_layout="dual_half", score_mode="ppca_specw",   combine="min", multiscale_only=True),
        _a("loc_k32_fp32_ppca_maha",   "local",  32, 32, None,   ms_layout="dual_half", score_mode="ppca_maha",    combine="min", multiscale_only=True),
    ]


# ==============================================================================
# 2. Atomic I/O, Timm Auto-Check, & Category Resolution
# ==============================================================================
def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2))


def resolve_categories(pilot: str, categories_arg: str) -> list[tuple[str, str]]:
    from experiments.datasets.mvtec_ad2 import MVTEC_AD2_CATEGORIES
    from experiments.datasets.mvtec_visa import MVTEC_CATEGORIES, VISA_CATEGORIES

    if categories_arg.strip():
        out: list[tuple[str, str]] = []
        mv_set, vs_set, ad2_set = set(MVTEC_CATEGORIES), set(VISA_CATEGORIES), set(MVTEC_AD2_CATEGORIES)
        for raw in categories_arg.split(","):
            tok = raw.strip()
            if not tok:
                continue
            if ":" in tok:
                ds, cat = tok.split(":", 1)
                out.append((ds.strip(), cat.strip()))
            elif "/" in tok:
                ds, cat = tok.split("/", 1)
                out.append((ds.strip(), cat.strip()))
            elif tok in mv_set:
                out.append(("mvtec_ad", tok))
            elif tok in vs_set:
                out.append(("visa", tok))
            elif tok in ad2_set:
                out.append(("mvtec_ad2", tok))
            else:
                raise ValueError(f"Unknown category {tok!r}; prefix with mvtec_ad:, visa:, or mvtec_ad2:")
        return out

    if pilot == "pilot6":
        return list(PILOT6_CLASSES)
    if pilot == "pilot8":
        return list(PILOT8_CLASSES)
    if pilot == "dev27":
        return [("mvtec_ad", c) for c in MVTEC_CATEGORIES] + [("visa", c) for c in VISA_CATEGORIES]
    if pilot == "ad2_public":
        return [("mvtec_ad2", c) for c in MVTEC_AD2_CATEGORIES]
    raise ValueError(f"Unknown --pilot {pilot!r}; choose pilot6, pilot8, dev27, or ad2_public")


def resolve_backbones(stage: str, backbones_arg: str) -> list[str]:
    if backbones_arg.strip():
        bks = [b.strip() for b in backbones_arg.split(",") if b.strip()]
        for b in bks:
            if b not in LIGHTWEIGHT_BACKBONES:
                raise ValueError(f"Unknown backbone {b!r}; valid: {sorted(LIGHTWEIGHT_BACKBONES)}")
        return bks
    if stage == "ad2_public":
        return list(DEFAULT_AD2_PUBLIC_BACKBONES)
    if stage == "ppca_pilot":
        return ["dinov3_sp16"]
    if stage == "dev27_final":
        return list(DEFAULT_DEV27_FINAL_BACKBONES)
    if stage == "refine_local":
        return list(DEFAULT_REFINE_BACKBONES)
    if stage == "res_sweep":
        return list(DEFAULT_RES_SWEEP_BACKBONES)
    return list(DEFAULT_SCREEN_BACKBONES)


def ensure_timm_for_backbones(backbones: Sequence[str], *, auto_upgrade: bool = True) -> None:
    """Check if timm supports requested DINOv3 models; optionally upgrade timm once."""
    need_d3 = [LIGHTWEIGHT_BACKBONES[b]["timm_id"] for b in backbones if LIGHTWEIGHT_BACKBONES[b].get("requires_dinov3")]
    if not need_d3:
        return
    try:
        import timm
    except ImportError:
        if not auto_upgrade:
            raise
        print("[timm] Installing timm ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=True)
        import timm

    missing = [mid for mid in need_d3 if not timm.is_model(mid)]
    if missing and auto_upgrade:
        print(f"[timm] {len(missing)} DINOv3 model(s) missing in timm {timm.__version__}; upgrading timm once ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=True)
        importlib.invalidate_caches()
        # Reload timm registry if already imported
        for mod_name in list(sys.modules):
            if mod_name == "timm" or mod_name.startswith("timm."):
                del sys.modules[mod_name]
        import timm as timm_new
        print(f"[timm] Upgraded to timm {timm_new.__version__}", flush=True)


def model_fp16_mib(model: torch.nn.Module) -> float:
    """Shared backbone weight footprint in MiB assuming FP16 storage (2 B/param)."""
    n_params = sum(int(p.numel()) for p in model.parameters())
    return round(float(n_params * 2) / (1024.0 * 1024.0), 2)


def _adaptive_batch_size(base_bs: int, side: int) -> int:
    if side >= 1024:
        return max(1, min(base_bs, 2))
    if side >= 896:
        return max(1, min(base_bs, 4))
    if side >= 784:
        return max(1, min(base_bs, 6))
    return max(1, base_bs)


# ==============================================================================
# 3. Evaluation Helper Across Arms (Shared by Real & Smoke Test)
# ==============================================================================
def evaluate_arms_on_class(
    *,
    stage: str,
    backbone: str,
    block_mode: str,
    res_combo: str,
    res_px: str,
    dataset: str,
    cls_name: str,
    shared_mib: float,
    labels: np.ndarray,
    masks: np.ndarray,
    n_train: int,
    n_test: int,
    scale_fits: list[dict[str, Any]],
    test_tokens: list[torch.Tensor],
    arms: list[dict[str, Any]],
    device: torch.device,
    caches: list[SimpleCholeskyCache] | None = None,
    evaluator: ExtendedLocalization | None = None,
    eval_size: tuple[int, int] = (256, 256),
) -> list[dict[str, Any]]:
    if caches is None:
        caches = [SimpleCholeskyCache(int(sf["D"]), device) for sf in scale_fits]
    if evaluator is None:
        evaluator = ExtendedLocalization(masks).on_device(device)

    tier = CLASS_DIFFICULTY_TIER.get((dataset, cls_name), "Other")
    rows: list[dict[str, Any]] = []

    for arm_cfg in arms:
        n_s = len(scale_fits)
        if n_s == 1 and arm_cfg.get("multiscale_only", False):
            continue
        if n_s > 1 and arm_cfg.get("single_scale_only", False):
            continue

        fam = arm_cfg["family"]
        k = int(arm_cfg["k"])
        bits = int(arm_cfg["bits"])
        budget_kib = arm_cfg["budget_kib"]
        combine = arm_cfg["combine"]
        fusion = arm_cfg.get("fusion", "fuse_raw" if fam == "global" else "fuse_divm")
        cluster_norm = arm_cfg.get("cluster_norm", "none" if fam in ("global", "shared") else "div_m")
        rank_policy = arm_cfg.get("rank_policy", "per_cluster")
        ms_layout = arm_cfg.get("ms_layout", "hybrid")

        # Multi-scale layout: hybrid (coarse=Global K=1) vs dual_half (K//2, K) vs dual_equal (K, K)
        if n_s == 1 or fam == "global" or k == 1:
            ks_arg: tuple[int, ...] = tuple([k] * n_s)
            b_splits = None
        elif ms_layout == "dual_half":
            k_coarse = max(2, k // 2)
            ks_arg = tuple([k_coarse] * (n_s - 1) + [k])
            b_splits = (0.35, 0.65) if n_s == 2 else (0.20, 0.30, 0.50)
        elif ms_layout == "dual_equal":
            ks_arg = tuple([k] * n_s)
            b_splits = (0.50, 0.50) if n_s == 2 else (0.33, 0.33, 0.34)
        else:
            ks_arg = tuple([1] * (n_s - 1) + [k])
            b_splits = (0.25, 0.75) if n_s == 2 else (0.15, 0.20, 0.65)

        if fam == "shared":
            bank, meta = encode_shared_bank(
                scale_fits,
                ks=ks_arg,
                bits=bits,
                budget_kib=budget_kib,
                weighted=bool(arm_cfg.get("weighted", False)),
                combine=combine,
                fusion=fusion,
                budget_splits=b_splits,
                caches=caches,
                device=device,
            )
        else:
            bank, meta = encode_local_bank(
                scale_fits,
                ks=ks_arg,
                bits=bits,
                budget_kib=budget_kib,
                side_mode=arm_cfg.get("side_mode", "minor"),
                use_proj_mean=True,
                combine=combine,
                fusion=fusion,
                cluster_norm=cluster_norm,
                rank_policy=rank_policy,
                score_mode=arm_cfg.get("score_mode", "residual"),
                ppca_damp=float(arm_cfg.get("ppca_damp", 0.01)),
                bound_beta=float(arm_cfg.get("bound_beta", 0.25)),
                top_k_gate=int(arm_cfg.get("top_k_gate", 2)),
                budget_splits=b_splits,
                caches=caches,
                device=device,
            )

        t0 = perf_counter()
        img_scores, maps = score_simple_local_bank(
            test_tokens, bank, device, out_size=eval_size, batch_size=16
        )
        score_ms = (perf_counter() - t0) * 1000.0

        metrics = evaluate_predictions(
            labels, masks, img_scores, maps, device, evaluator=evaluator, out_size=eval_size
        )
        sm_val = metrics.get("small_aupro_05")

        rows.append({
            "stage": stage,
            "backbone": backbone,
            "block_mode": block_mode,
            "res_combo": res_combo,
            "res_px": res_px,
            "dataset": dataset,
            "cls": cls_name,
            "tier": tier,
            "arm": arm_cfg["arm"],
            "family": fam,
            "k": k,
            "bits": bits,
            "budget_kib": "" if budget_kib is None else float(budget_kib),
            "side_mode": arm_cfg.get("side_mode", "minor"),
            "combine": combine,
            "cluster_norm": cluster_norm,
            "rank_policy": rank_policy,
            "ms_layout": ms_layout if n_s > 1 else "1s",
            "shared_mib": round(float(shared_mib), 2),
            "raw_bytes": meta["raw_bytes"],
            "kib": meta["kib"],
            "cols_per_scale": "+".join(str(c) for c in meta["cols_per_scale"]),
            "k_top_frac": meta["k_top_frac"],
            "n_top_clusters": meta["n_top_clusters"],
            "aupro_05_pct": round(100.0 * float(metrics["aupro_05"]), 4),
            "aupro_30_pct": round(100.0 * float(metrics["aupro_30"]), 4),
            "small_aupro_05_pct": round(100.0 * float(sm_val), 4) if sm_val is not None else "",
            "pixel_ap_pct": round(100.0 * float(metrics["pixel_ap"]), 4),
            "pixel_auroc_pct": round(100.0 * float(metrics.get("pixel_auroc", 0.0)), 4),
            "image_auroc_pct": round(100.0 * float(metrics["image_auroc"]), 4),
            "delta_spec_norm": meta["delta_spec_norm"],
            "prop1_delta_lt_1_frac": meta["prop1_delta_lt_1_frac"],
            "prop1_bound_pass_frac": meta["prop1_bound_pass_frac"],
            "build_energy_ratio": meta["build_energy_ratio"],
            "encode_ms": meta["encode_ms"],
            "load_ms": meta["load_ms"],
            "score_ms": round(score_ms, 2),
            "n_train": int(n_train),
            "n_test": int(n_test),
        })
        del bank, img_scores, maps

    return rows


# ==============================================================================
# 4. Streaming Extraction Workers (Stage 1 Screen & Stage 2 Res-Sweep)
# ==============================================================================
@torch.no_grad()
def _extract_views_to_memmaps(
    paths: list[Path],
    model: torch.nn.Module,
    spec: dict[str, Any],
    side: int,
    view_names: Sequence[str],
    device: torch.device,
    tmp_dir: Path,
    *,
    tag: str,
    batch_size: int,
    workers: int,
) -> tuple[dict[str, np.memmap], list[Path]]:
    """Extract requested views at one resolution `side` directly into FP16 disk memmaps."""
    n_imgs = len(paths)
    stride = int(spec["stride"])
    dim = int(spec["dim"])
    n_patches = (side // stride) ** 2
    in_dtype = torch.float16 if device.type == "cuda" else torch.float32
    bs = _adaptive_batch_size(batch_size, side)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    memmaps: dict[str, np.memmap] = {}
    mm_paths: list[Path] = []
    for vn in view_names:
        mp = tmp_dir / f"{tag}_{side}_{vn}_{os.getpid()}.f16"
        mm_paths.append(mp)
        memmaps[vn] = np.memmap(mp, dtype=np.float16, mode="w+", shape=(n_imgs, n_patches, dim))

    mean = tuple(spec["mean"])
    std = tuple(spec["std"])
    cursor = 0
    for (batch,) in _iter_batches(paths, "full-frame", bs, sizes=(side,), mean=mean, std=std, workers=workers):
        cur_bs = int(batch.shape[0])
        x = batch.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda"))
        views = extract_multiblock_views(model, spec, x, side)
        for vn in view_names:
            memmaps[vn][cursor : cursor + cur_bs] = views[vn].detach().cpu().to(torch.float16).numpy()
        cursor += cur_bs

    for mm in memmaps.values():
        mm.flush()
    return memmaps, mm_paths


@torch.no_grad()
def _extract_views_in_memory(
    paths: list[Path],
    model: torch.nn.Module,
    spec: dict[str, Any],
    side: int,
    view_names: Sequence[str],
    device: torch.device,
    *,
    batch_size: int,
    workers: int,
) -> dict[str, torch.Tensor]:
    """Extract test tokens for one resolution `side` as CPU float16 tensors."""
    in_dtype = torch.float16 if device.type == "cuda" else torch.float32
    bs = _adaptive_batch_size(batch_size, side)
    mean = tuple(spec["mean"])
    std = tuple(spec["std"])
    buckets: dict[str, list[torch.Tensor]] = {vn: [] for vn in view_names}
    for (batch,) in _iter_batches(paths, "full-frame", bs, sizes=(side,), mean=mean, std=std, workers=workers):
        x = batch.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda"))
        views = extract_multiblock_views(model, spec, x, side)
        for vn in view_names:
            buckets[vn].append(views[vn].detach().cpu().to(torch.float16))
    return {vn: torch.cat(buckets[vn], dim=0) for vn in view_names}


def _close_and_unlink(memmaps: dict[str, np.memmap], paths: list[Path]) -> None:
    for vn in list(memmaps.keys()):
        mm = memmaps.pop(vn)
        try:
            mm._mmap.close()
        except Exception:
            pass
    for p in paths:
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass
    gc.collect()


def _run_screen_for_backbone(
    backbone: str,
    tasks: list[tuple[str, str]],
    roots: dict[str, Path],
    out_dir: Path,
    tmp_dir: Path,
    device: torch.device,
    *,
    batch_size: int,
    workers: int,
    no_resume: bool,
    tag: str,
) -> None:
    from experiments.datasets.mvtec_visa import load_mvtec_category, load_visa_category

    spec = LIGHTWEIGHT_BACKBONES[backbone]
    side_low, _, side_hi, _ = spec["res_levels"]
    res_px = f"{side_low}+{side_hi}"
    arms = make_screen_arms()
    req_ks = sorted(set(int(a["k"]) for a in arms))

    # Check if all checkpoints already exist before downloading weights
    pending = [
        (ds, cat) for ds, cat in tasks
        if no_resume or not (out_dir / "checkpoints" / "screen" / backbone / f"{ds}__{cat}.json").is_file()
    ]
    if not pending:
        print(f"{tag} [screen/{backbone}] all {len(tasks)} classes resumed", flush=True)
        return

    print(f"{tag} [screen/{backbone}] loading {spec['timm_id']} ({spec['params_m']}M, D={spec['dim']}) ...", flush=True)
    model = load_lightweight_encoder(backbone, device, verify_sanity=True)
    shared_mib = model_fp16_mib(model)

    try:
        for idx, (ds, cat) in enumerate(pending, 1):
            ckpt = out_dir / "checkpoints" / "screen" / backbone / f"{ds}__{cat}.json"
            t0 = perf_counter()
            split = (
                load_mvtec_category(roots[ds], cat, mask_size=(256, 256))
                if ds == "mvtec_ad"
                else load_visa_category(roots[ds], cat, mask_size=(256, 256))
            )
            print(
                f"{tag} [screen/{backbone}] [{idx}/{len(pending)}] {ds}/{cat} "
                f"(train={len(split.train_paths)}, test={len(split.test_paths)}, res={res_px}) ...",
                flush=True,
            )

            # Fit low views (mid, mid_late, late) & hi views (mid, mid_late) with streaming memmaps
            fits_low: dict[str, dict[str, Any]] = {}
            fits_hi: dict[str, dict[str, Any]] = {}

            mm_low, p_low = _extract_views_to_memmaps(
                split.train_paths, model, spec, side_low, ("mid", "mid_late", "late"),
                device, tmp_dir, tag=f"{backbone}_{cat}_low", batch_size=batch_size, workers=workers,
            )
            try:
                # Hybrid 2s layout: coarse low scale only needs K=1 (global anchor) -> ~2x faster fitting!
                for vn, mm in mm_low.items():
                    fits_low[vn] = fit_simple_local_from_memmap(mm, ks=(1,), seed=0, device=device)
            finally:
                _close_and_unlink(mm_low, p_low)

            mm_hi, p_hi = _extract_views_to_memmaps(
                split.train_paths, model, spec, side_hi, ("mid", "mid_late"),
                device, tmp_dir, tag=f"{backbone}_{cat}_hi", batch_size=batch_size, workers=workers,
            )
            try:
                for vn, mm in mm_hi.items():
                    fits_hi[vn] = fit_simple_local_from_memmap(mm, ks=req_ks, seed=0, device=device)
            finally:
                _close_and_unlink(mm_hi, p_hi)

            # Extract test tokens once per scale
            test_low = _extract_views_in_memory(
                split.test_paths, model, spec, side_low, ("mid", "mid_late", "late"),
                device, batch_size=batch_size, workers=workers,
            )
            test_hi = _extract_views_in_memory(
                split.test_paths, model, spec, side_hi, ("mid", "mid_late"),
                device, batch_size=batch_size, workers=workers,
            )

            evaluator = ExtendedLocalization(split.masks).on_device(device)
            all_rows: list[dict[str, Any]] = []
            for bm_name, (v_low, v_hi) in SCREEN_BLOCK_MODES.items():
                rows = evaluate_arms_on_class(
                    stage="screen",
                    backbone=backbone,
                    block_mode=bm_name,
                    res_combo="2s_low_hi",
                    res_px=res_px,
                    dataset=ds,
                    cls_name=cat,
                    shared_mib=shared_mib,
                    labels=split.labels,
                    masks=split.masks,
                    n_train=len(split.train_paths),
                    n_test=len(split.test_paths),
                    scale_fits=[fits_low[v_low], fits_hi[v_hi]],
                    test_tokens=[test_low[v_low], test_hi[v_hi]],
                    arms=arms,
                    device=device,
                    evaluator=evaluator,
                )
                all_rows.extend(rows)

            elapsed_s = perf_counter() - t0
            atomic_write_json(ckpt, {
                "stage": "screen",
                "backbone": backbone,
                "dataset": ds,
                "category": cat,
                "shared_mib": shared_mib,
                "elapsed_s": round(elapsed_s, 2),
                "rows": all_rows,
            })
            mid_map = {r["arm"]: r["aupro_05_pct"] for r in all_rows if r["block_mode"] == "mid"}
            print(
                f"{tag}   done {backbone} {ds}/{cat} ({elapsed_s:.1f}s) | "
                f"Glob64={mid_map.get('glob_comp_64k', 0):.2f} "
                f"Sh16={mid_map.get('shared_k16_64k', 0):.2f} "
                f"Loc8_256={mid_map.get('loc_k8_b4_256k', 0):.2f} "
                f"Loc32_1M={mid_map.get('loc_k32_b4_1024k', 0):.2f} "
                f"FP32_K32={mid_map.get('loc_k32_fp32_full', 0):.2f}",
                flush=True,
            )
            del fits_low, fits_hi, test_low, test_hi, split, evaluator, all_rows
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _run_res_sweep_for_backbone(
    backbone: str,
    tasks: list[tuple[str, str]],
    roots: dict[str, Path],
    out_dir: Path,
    tmp_dir: Path,
    device: torch.device,
    *,
    block_mode: str,
    batch_size: int,
    workers: int,
    no_resume: bool,
    tag: str,
) -> None:
    from experiments.datasets.mvtec_visa import load_mvtec_category, load_visa_category

    spec = LIGHTWEIGHT_BACKBONES[backbone]
    levels = tuple(int(s) for s in spec["res_levels"])
    arms = make_res_sweep_arms()
    req_ks = sorted(set(int(a["k"]) for a in arms))
    view_name = block_mode if block_mode in ("mid", "mid_late", "late") else "mid"

    pending = [
        (ds, cat) for ds, cat in tasks
        if no_resume or not (out_dir / "checkpoints" / "res_sweep" / backbone / f"{ds}__{cat}.json").is_file()
    ]
    if not pending:
        print(f"{tag} [res_sweep/{backbone}] all {len(tasks)} classes resumed", flush=True)
        return

    print(f"{tag} [res_sweep/{backbone}] loading {spec['timm_id']} (levels={levels}, view={view_name}) ...", flush=True)
    model = load_lightweight_encoder(backbone, device, verify_sanity=True)
    shared_mib = model_fp16_mib(model)

    try:
        for idx, (ds, cat) in enumerate(pending, 1):
            ckpt = out_dir / "checkpoints" / "res_sweep" / backbone / f"{ds}__{cat}.json"
            t0 = perf_counter()
            split = (
                load_mvtec_category(roots[ds], cat, mask_size=(256, 256))
                if ds == "mvtec_ad"
                else load_visa_category(roots[ds], cat, mask_size=(256, 256))
            )
            print(
                f"{tag} [res_sweep/{backbone}] [{idx}/{len(pending)}] {ds}/{cat} "
                f"(train={len(split.train_paths)}, test={len(split.test_paths)}) ...",
                flush=True,
            )

            # Stream ONE resolution level at a time so disk & RAM stay minimal even at 1024 px
            level_fits: list[dict[str, Any]] = []
            level_caches: list[SimpleCholeskyCache] = []
            for lv_idx, side in enumerate(levels):
                mm_d, mm_ps = _extract_views_to_memmaps(
                    split.train_paths, model, spec, side, (view_name,),
                    device, tmp_dir, tag=f"{backbone}_{cat}_lv{lv_idx}", batch_size=batch_size, workers=workers,
                )
                try:
                    fit = fit_simple_local_from_memmap(mm_d[view_name], ks=req_ks, seed=0, device=device)
                    level_fits.append(fit)
                    level_caches.append(SimpleCholeskyCache(int(fit["D"]), device))
                finally:
                    _close_and_unlink(mm_d, mm_ps)

            level_tests: list[torch.Tensor] = []
            for side in levels:
                td = _extract_views_in_memory(
                    split.test_paths, model, spec, side, (view_name,),
                    device, batch_size=batch_size, workers=workers,
                )
                level_tests.append(td[view_name])

            evaluator = ExtendedLocalization(split.masks).on_device(device)
            all_rows: list[dict[str, Any]] = []
            for combo_name, lv_indices in RES_COMBOS.items():
                res_px = "+".join(str(levels[i]) for i in lv_indices)
                rows = evaluate_arms_on_class(
                    stage="res_sweep",
                    backbone=backbone,
                    block_mode=view_name,
                    res_combo=combo_name,
                    res_px=res_px,
                    dataset=ds,
                    cls_name=cat,
                    shared_mib=shared_mib,
                    labels=split.labels,
                    masks=split.masks,
                    n_train=len(split.train_paths),
                    n_test=len(split.test_paths),
                    scale_fits=[level_fits[i] for i in lv_indices],
                    test_tokens=[level_tests[i] for i in lv_indices],
                    arms=arms,
                    device=device,
                    caches=[level_caches[i] for i in lv_indices],
                    evaluator=evaluator,
                )
                all_rows.extend(rows)

            elapsed_s = perf_counter() - t0
            atomic_write_json(ckpt, {
                "stage": "res_sweep",
                "backbone": backbone,
                "dataset": ds,
                "category": cat,
                "shared_mib": shared_mib,
                "elapsed_s": round(elapsed_s, 2),
                "rows": all_rows,
            })
            print(f"{tag}   done res_sweep {backbone} {ds}/{cat} ({elapsed_s:.1f}s, {len(all_rows)} rows)", flush=True)
            del level_fits, level_caches, level_tests, split, evaluator, all_rows
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _run_mid_hi_stage_for_backbone(
    stage: str,
    backbone: str,
    tasks: list[tuple[str, str]],
    roots: dict[str, Path],
    out_dir: Path,
    tmp_dir: Path,
    device: torch.device,
    *,
    arms: list[dict[str, Any]],
    req_ks: list[int],
    block_mode: str,
    batch_size: int,
    workers: int,
    no_resume: bool,
    tag: str,
) -> None:
    """Shared streaming runner for mid+hi stages (``refine_local``, ``dev27_final``, and ``ad2_public``)."""
    from experiments.datasets.mvtec_ad2 import load_mvtec_ad2_public_category
    from experiments.datasets.mvtec_visa import load_mvtec_category, load_visa_category

    spec = LIGHTWEIGHT_BACKBONES[backbone]
    all_levels = tuple(int(s) for s in spec["res_levels"])
    levels = tuple(all_levels[i] for i in REFINE_LEVEL_INDICES)
    view_name = block_mode if block_mode in ("mid", "mid_late", "late") else "mid"

    pending = [
        (ds, cat) for ds, cat in tasks
        if no_resume or not (out_dir / "checkpoints" / stage / backbone / f"{ds}__{cat}.json").is_file()
    ]
    if not pending:
        print(f"{tag} [{stage}/{backbone}] all {len(tasks)} classes resumed", flush=True)
        return

    print(f"{tag} [{stage}/{backbone}] loading {spec['timm_id']} (levels={levels}, view={view_name}, ks={req_ks}) ...", flush=True)
    model = load_lightweight_encoder(backbone, device, verify_sanity=True)
    shared_mib = model_fp16_mib(model)

    try:
        for idx, (ds, cat) in enumerate(pending, 1):
            ckpt = out_dir / "checkpoints" / stage / backbone / f"{ds}__{cat}.json"
            t0 = perf_counter()
            if ds == "mvtec_ad":
                split = load_mvtec_category(roots[ds], cat, mask_size=(256, 256))
            elif ds == "visa":
                split = load_visa_category(roots[ds], cat, mask_size=(256, 256))
            elif ds == "mvtec_ad2":
                split = load_mvtec_ad2_public_category(roots[ds], cat, mask_size=(256, 256))
            else:
                raise ValueError(f"Unsupported dataset {ds!r}")
            print(
                f"{tag} [{stage}/{backbone}] [{idx}/{len(pending)}] {ds}/{cat} "
                f"(train={len(split.train_paths)}, test={len(split.test_paths)}, levels={levels}) ...",
                flush=True,
            )

            level_fits: list[dict[str, Any]] = []
            level_caches: list[SimpleCholeskyCache] = []
            for lv_idx, side in enumerate(levels):
                mm_d, mm_ps = _extract_views_to_memmaps(
                    split.train_paths, model, spec, side, (view_name,),
                    device, tmp_dir, tag=f"{backbone}_{cat}_{stage}{lv_idx}", batch_size=batch_size, workers=workers,
                )
                try:
                    fit = fit_simple_local_from_memmap(mm_d[view_name], ks=req_ks, seed=0, device=device)
                    level_fits.append(fit)
                    level_caches.append(SimpleCholeskyCache(int(fit["D"]), device))
                finally:
                    _close_and_unlink(mm_d, mm_ps)

            level_tests: list[torch.Tensor] = []
            for side in levels:
                td = _extract_views_in_memory(
                    split.test_paths, model, spec, side, (view_name,),
                    device, batch_size=batch_size, workers=workers,
                )
                level_tests.append(td[view_name])

            evaluator = ExtendedLocalization(split.masks).on_device(device)
            all_rows: list[dict[str, Any]] = []
            for combo_name, lv_indices in REFINE_COMBOS.items():
                res_px = "+".join(str(levels[i]) for i in lv_indices)
                rows = evaluate_arms_on_class(
                    stage=stage,
                    backbone=backbone,
                    block_mode=view_name,
                    res_combo=combo_name,
                    res_px=res_px,
                    dataset=ds,
                    cls_name=cat,
                    shared_mib=shared_mib,
                    labels=split.labels,
                    masks=split.masks,
                    n_train=len(split.train_paths),
                    n_test=len(split.test_paths),
                    scale_fits=[level_fits[i] for i in lv_indices],
                    test_tokens=[level_tests[i] for i in lv_indices],
                    arms=arms,
                    device=device,
                    caches=[level_caches[i] for i in lv_indices],
                    evaluator=evaluator,
                )
                all_rows.extend(rows)

            elapsed_s = perf_counter() - t0
            atomic_write_json(ckpt, {
                "stage": stage,
                "backbone": backbone,
                "dataset": ds,
                "category": cat,
                "shared_mib": shared_mib,
                "elapsed_s": round(elapsed_s, 2),
                "rows": all_rows,
            })
            m1s = {r["arm"]: r["aupro_05_pct"] for r in all_rows if r["res_combo"] == "1s_mid"}
            m2s = {r["arm"]: r["aupro_05_pct"] for r in all_rows if r["res_combo"] == "2s_mid_hi"}
            if stage == "ppca_pilot":
                print(
                    f"{tag}   done ppca_pilot {backbone} {ds}/{cat} ({elapsed_s:.1f}s) | "
                    f"G64={m2s.get('glob_comp_64k', 0):.2f} "
                    f"D16={m2s.get('loc_k16_b4_512k_dual', 0):.2f} "
                    f"Top2={m2s.get('loc_k16_b4_512k_top2', 0):.2f} "
                    f"Bnd={m2s.get('loc_k16_b4_512k_bound', 0):.2f} "
                    f"PMaha={m2s.get('loc_k16_b4_512k_ppca_maha', 0):.2f} "
                    f"PLSE={m2s.get('loc_k16_b4_512k_ppca_lse', 0):.2f} "
                    f"PSpec={m2s.get('loc_k16_b4_512k_ppca_specw', 0):.2f} "
                    f"P32M={m2s.get('loc_k32_b4_1024k_ppca_maha', 0):.2f}",
                    flush=True,
                )
            elif stage in ("dev27_final", "ad2_public"):
                print(
                    f"{tag}   done {stage} {backbone} {ds}/{cat} ({elapsed_s:.1f}s) | "
                    f"G64={m2s.get('glob_comp_64k', 0):.2f} "
                    f"L4_64={m2s.get('loc_k4_b4_64k_divm', 0):.2f} "
                    f"D8_256={m2s.get('loc_k8_b4_256k_dual', 0):.2f} "
                    f"D16_512={m2s.get('loc_k16_b4_512k_dual', 0):.2f} "
                    f"D32_1M={m2s.get('loc_k32_b4_1024k_dual', 0):.2f} "
                    f"D32eq={m2s.get('loc_k32_b4_1024k_dualeq', 0):.2f} "
                    f"1s_K32={m1s.get('loc_k32_b4_1024k_divm', 0):.2f}",
                    flush=True,
                )
            else:
                print(
                    f"{tag}   done refine_local {backbone} {ds}/{cat} ({elapsed_s:.1f}s) | "
                    f"1s K8 raw={m1s.get('loc_k8_b4_256k_raw', 0):.2f} divm={m1s.get('loc_k8_b4_256k_divm', 0):.2f} "
                    f"unif={m1s.get('loc_k8_b4_256k_unif', 0):.2f} | "
                    f"1s K32 divm={m1s.get('loc_k32_b4_1024k_divm', 0):.2f} | "
                    f"2s dual32={m2s.get('loc_k32_b4_1024k_dual', 0):.2f}",
                    flush=True,
                )
            del level_fits, level_caches, level_tests, split, evaluator, all_rows
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _run_refine_local_for_backbone(
    backbone: str,
    tasks: list[tuple[str, str]],
    roots: dict[str, Path],
    out_dir: Path,
    tmp_dir: Path,
    device: torch.device,
    *,
    block_mode: str,
    batch_size: int,
    workers: int,
    no_resume: bool,
    tag: str,
) -> None:
    """Fast targeted stage (~12-15 min T4x2): mid+hi scales only (640 & 896), testing Fix #1 & Dual-Local."""
    arms = make_refine_local_arms()
    req_ks = sorted(
        set(int(a["k"]) for a in arms)
        | {max(2, int(a["k"]) // 2) for a in arms if a["k"] > 1 and a.get("ms_layout") == "dual_half"}
    )
    _run_mid_hi_stage_for_backbone(
        "refine_local", backbone, tasks, roots, out_dir, tmp_dir, device,
        arms=arms, req_ks=req_ks, block_mode=block_mode, batch_size=batch_size,
        workers=workers, no_resume=no_resume, tag=tag,
    )


def _run_dev27_final_for_backbone(
    backbone: str,
    tasks: list[tuple[str, str]],
    roots: dict[str, Path],
    out_dir: Path,
    tmp_dir: Path,
    device: torch.device,
    *,
    block_mode: str = "mid",
    batch_size: int,
    workers: int,
    no_resume: bool,
    tag: str,
) -> None:
    """Full Dev-27 publication stage (~70 min T4x2 for 2 DINOv3 backbones): mid+hi scales, 9 curated arms."""
    arms = make_dev27_final_arms()
    req_ks = [1, 4, 8, 16, 32]
    _run_mid_hi_stage_for_backbone(
        "dev27_final", backbone, tasks, roots, out_dir, tmp_dir, device,
        arms=arms, req_ks=req_ks, block_mode=block_mode, batch_size=batch_size,
        workers=workers, no_resume=no_resume, tag=tag,
    )


def _run_ad2_public_for_backbone(
    backbone: str,
    tasks: list[tuple[str, str]],
    roots: dict[str, Path],
    out_dir: Path,
    tmp_dir: Path,
    device: torch.device,
    *,
    block_mode: str = "mid",
    batch_size: int,
    workers: int,
    no_resume: bool,
    tag: str,
) -> None:
    """Frozen blind transfer evaluation on MVTec AD 2 public (8 classes) using the exact Dev-27 9-arm suite."""
    arms = make_dev27_final_arms()
    req_ks = [1, 4, 8, 16, 32]
    _run_mid_hi_stage_for_backbone(
        "ad2_public", backbone, tasks, roots, out_dir, tmp_dir, device,
        arms=arms, req_ks=req_ks, block_mode=block_mode, batch_size=batch_size,
        workers=workers, no_resume=no_resume, tag=tag,
    )


def _run_ppca_pilot_for_backbone(
    backbone: str,
    tasks: list[tuple[str, str]],
    roots: dict[str, Path],
    out_dir: Path,
    tmp_dir: Path,
    device: torch.device,
    *,
    block_mode: str = "mid",
    batch_size: int,
    workers: int,
    no_resume: bool,
    tag: str,
) -> None:
    """Fast Complement-PPCA & Bounded Local ablation (18 arms on 2s_mid_hi, ~10 min T4x2 on AD2/Pilot-6)."""
    arms = make_ppca_pilot_arms()
    req_ks = [1, 4, 8, 16, 32]
    _run_mid_hi_stage_for_backbone(
        "ppca_pilot", backbone, tasks, roots, out_dir, tmp_dir, device,
        arms=arms, req_ks=req_ks, block_mode=block_mode, batch_size=batch_size,
        workers=workers, no_resume=no_resume, tag=tag,
    )


# ==============================================================================
# 5. Hardware Benchmark Stage (GPU FP16 + CPU-4T FP32 Latency / VRAM / RSS)
# ==============================================================================
def _get_rss_mib() -> float:
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0
    except Exception:
        pass
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


@torch.no_grad()
def run_bench_hw(
    backbones: list[str],
    out_dir: Path,
    *,
    warmup: int = 3,
    n_gpu_iters: int = 15,
    n_cpu_iters: int = 5,
    cpu_threads: int = 4,
) -> list[dict[str, Any]]:
    """Measure real GPU (if CUDA) latency/VRAM and CPU-4T latency/RSS for each (backbone, res_level)."""
    rows: list[dict[str, Any]] = []
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "None"

    for bk in backbones:
        spec = LIGHTWEIGHT_BACKBONES[bk]
        levels = tuple(int(s) for s in spec["res_levels"])
        try:
            # GPU timing
            gpu_stats: dict[int, tuple[float, float, float]] = {}
            fp16_mib = float(spec["fp16_mib"])
            if has_cuda:
                dev = torch.device("cuda:0")
                model_g = load_lightweight_encoder(bk, dev, verify_sanity=False)
                fp16_mib = model_fp16_mib(model_g)
                for side in levels:
                    x = torch.randn((1, 3, side, side), dtype=torch.float16, device=dev)
                    torch.cuda.reset_peak_memory_stats(dev)
                    for _ in range(warmup):
                        _ = extract_multiblock_views(model_g, spec, x, side)
                    torch.cuda.synchronize(dev)
                    times_ms = []
                    for _ in range(n_gpu_iters):
                        t0 = perf_counter()
                        _ = extract_multiblock_views(model_g, spec, x, side)
                        torch.cuda.synchronize(dev)
                        times_ms.append((perf_counter() - t0) * 1000.0)
                    peak_vram = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
                    gpu_stats[side] = (
                        float(np.percentile(times_ms, 50)),
                        float(np.percentile(times_ms, 95)),
                        peak_vram,
                    )
                del model_g
                gc.collect()
                torch.cuda.empty_cache()

            # CPU-4T timing
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(cpu_threads)
            model_c = load_lightweight_encoder(bk, torch.device("cpu"), verify_sanity=False)
            fp16_mib = model_fp16_mib(model_c)
            for lv_name, side in zip(RES_LEVEL_NAMES, levels):
                x = torch.randn((1, 3, side, side), dtype=torch.float32)
                for _ in range(max(1, warmup // 2)):
                    _ = extract_multiblock_views(model_c, spec, x, side)
                times_ms = []
                for _ in range(n_cpu_iters):
                    t0 = perf_counter()
                    _ = extract_multiblock_views(model_c, spec, x, side)
                    times_ms.append((perf_counter() - t0) * 1000.0)
                cpu_p50 = float(np.percentile(times_ms, 50))
                cpu_p95 = float(np.percentile(times_ms, 95))
                rss_mib = _get_rss_mib()
                g_p50, g_p95, g_vram = gpu_stats.get(side, (0.0, 0.0, 0.0))
                rows.append({
                    "backbone": bk,
                    "res_level": lv_name,
                    "side_px": side,
                    "dim": int(spec["dim"]),
                    "fp16_mib": fp16_mib,
                    "gpu_name": gpu_name,
                    "gpu_p50_ms": round(g_p50, 2),
                    "gpu_p95_ms": round(g_p95, 2),
                    "gpu_fps": round(1000.0 / g_p50, 1) if g_p50 > 0 else 0.0,
                    "gpu_peak_vram_mib": round(g_vram, 1),
                    "cpu_threads": cpu_threads,
                    "cpu_p50_ms": round(cpu_p50, 2),
                    "cpu_p95_ms": round(cpu_p95, 2),
                    "cpu_fps": round(1000.0 / cpu_p50, 2) if cpu_p50 > 0 else 0.0,
                    "cpu_rss_mib": round(rss_mib, 1),
                })
            del model_c
            torch.set_num_threads(prev_threads)
            gc.collect()
        except Exception as exc:
            print(f"[bench_hw] ERROR on {bk}: {exc}", flush=True)
            rows.append({"backbone": bk, "res_level": "ERROR", "side_px": 0, "gpu_name": str(exc)})

    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        cols = list(rows[0].keys())
        with (out_dir / "hw_benchmark.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in cols})
        md = [
            "# Hardware Latency & Memory Benchmark",
            "| Backbone | Level | Side | FP16 MiB | GPU p50 (ms) | GPU FPS | Peak VRAM (MiB) | CPU-4T p50 (ms) | CPU FPS | RSS (MiB) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in rows:
            if r.get("res_level") == "ERROR":
                continue
            md.append(
                f"| `{r['backbone']}` | {r['res_level']} | {r['side_px']} | {r['fp16_mib']:.1f} | "
                f"{r['gpu_p50_ms']:.2f} | {r['gpu_fps']:.1f} | {r['gpu_peak_vram_mib']:.1f} | "
                f"{r['cpu_p50_ms']:.1f} | {r['cpu_fps']:.2f} | {r['cpu_rss_mib']:.1f} |"
            )
        atomic_write_text(out_dir / "hw_benchmark.md", "\n".join(md) + "\n")
    return rows


# ==============================================================================
# 6. Automatic 15-SOTA Comparison, Multi-SKU Break-Even, & Unified Report
# ==============================================================================
def compute_total_footprint_mib(shared_mib: float, class_kib: float, n_skus: int) -> float:
    return float(shared_mib) + float(n_skus) * (float(class_kib) / 1024.0)


def compute_breakeven_n(
    ours_shared_mib: float,
    ours_class_kib: float,
    sota_shared_mib: float,
    sota_class_kib: float,
) -> tuple[str, int | None]:
    """Compute SKU break-even N where Total_ours(N) <= Total_sota(N)."""
    d_shared = float(ours_shared_mib) - float(sota_shared_mib)  # MiB
    d_class_mib = (float(sota_class_kib) - float(ours_class_kib)) / 1024.0  # MiB saved per SKU

    if d_shared <= 0.0 and d_class_mib >= 0.0:
        return "Always (M>=1)", 1
    if d_class_mib > 1e-12:
        n_min = max(1, int(math.ceil(d_shared / d_class_mib)))
        return f"M>={n_min}", n_min
    if d_shared < 0.0 and d_class_mib < -1e-12:
        n_max = int(math.floor((-d_shared) / (-d_class_mib)))
        return f"M<={n_max}", n_max
    return "Larger", None


def _aggregate_class_rows(
    rows: list[dict[str, Any]],
    metric_keys: tuple[str, ...] = ("aupro_05_pct", "aupro_30_pct", "pixel_ap_pct", "image_auroc_pct"),
) -> dict[str, Any]:
    out: dict[str, Any] = {"n_classes": len(rows)}
    for mk in metric_keys:
        vals = [float(r[mk]) for r in rows if r.get(mk, "") != ""]
        out[mk] = round(float(np.mean(vals)), 3) if vals else 0.0
    # Per-dataset means (MVTec AD vs VisA)
    for ds_key in ("mvtec_ad", "visa"):
        sub = [float(r["aupro_05_pct"]) for r in rows if r.get("dataset") == ds_key]
        out[f"{ds_key}_aupro_05"] = round(float(np.mean(sub)), 3) if sub else None
    # Tier breakdowns (Hard-2 / Med-2 / Easy-2)
    for tier in ("Hard-2", "Med-2", "Easy-2"):
        sub = [float(r["aupro_05_pct"]) for r in rows if CLASS_DIFFICULTY_TIER.get((r["dataset"], r["cls"])) == tier]
        out[f"{tier}_aupro_05"] = round(float(np.mean(sub)), 2) if sub else None
    return out


def build_sota_comparison(
    our_rows: list[dict[str, Any]],
    *,
    sota_csv_path: Path | None = None,
    dinov2s_csv_path: Path | None = None,
    top_n_ours: int = 10,
    tie_tol_pp: float = 0.10,
) -> dict[str, Any]:
    """Compare our aggregated arms directly against all 15 locked SOTA baselines on the exact same classes."""
    if sota_csv_path is None:
        sota_csv_path = REPO_ROOT / "data" / "sota_lowmem" / "sota_lowmem_per_class.csv"
    if dinov2s_csv_path is None:
        dinov2s_csv_path = REPO_ROOT / "data" / "benchmark_100pct" / "dinov2s_16k_dev27_per_class.csv"

    eval_classes = sorted({(r["dataset"], r["cls"]) for r in our_rows})
    eval_set = set(eval_classes)

    # 1) Aggregate our arms by (stage, backbone, block_mode, res_combo, arm)
    by_cfg: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for r in our_rows:
        key = (r["stage"], r["backbone"], r["block_mode"], r["res_combo"], r["arm"])
        by_cfg.setdefault(key, []).append(r)

    our_entries: list[dict[str, Any]] = []
    our_per_class_map: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    for key, sub in by_cfg.items():
        st, bk, bm, rc, arm = key
        agg = _aggregate_class_rows(sub)
        shared_mib = round(float(np.mean([float(r["shared_mib"]) for r in sub])), 2)
        class_kib = round(float(np.mean([float(r["kib"]) for r in sub])), 2)
        label = f"OURS: {bk} / {bm} / {rc} / {arm}"
        entry = {
            "source": "ours",
            "method_id": f"{bk}__{bm}__{rc}__{arm}",
            "label": label,
            "category": f"Ours ({sub[0]['family']})",
            "train_free": "Yes",
            "stage": st,
            "backbone": bk,
            "block_mode": bm,
            "res_combo": rc,
            "arm": arm,
            "bits": int(sub[0]["bits"]),
            "k": int(sub[0]["k"]),
            "shared_mib": shared_mib,
            "class_kib": class_kib,
            **agg,
            "tot_m1_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 1), 2),
            "tot_m50_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 50), 2),
            "tot_m200_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 200), 2),
            "tot_m1000_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 1000), 2),
        }
        our_entries.append(entry)
        our_per_class_map[entry["method_id"]] = {
            (r["dataset"], r["cls"]): {
                "aupro_05_pct": float(r["aupro_05_pct"]),
                "pixel_ap_pct": float(r["pixel_ap_pct"]),
                "image_auroc_pct": float(r["image_auroc_pct"]),
            }
            for r in sub
        }

    our_entries.sort(key=lambda e: (-e["aupro_05_pct"], e["class_kib"], e["shared_mib"]))

    # 2) Load 15 locked SOTA baselines (MVTec AD / VisA) OR 10 locked MVTec AD 2 public baselines
    sota_entries: list[dict[str, Any]] = []
    sota_per_class_map: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    baseline_source = "data/sota_lowmem/sota_lowmem_per_class.csv"
    eval_datasets_set = {ds for ds, _ in eval_classes}

    if eval_datasets_set == {"mvtec_ad2"}:
        baseline_source = "data/holdouts/stage4_ad2_public.csv + data/external/stage8_external_frozen_table8.csv"
        st4_path = REPO_ROOT / "data" / "holdouts" / "stage4_ad2_public.csv"
        ext_path = REPO_ROOT / "data" / "external" / "stage8_external_frozen_table8.csv"
        st4_rows = list(csv.DictReader(st4_path.open("r", encoding="utf-8", newline=""))) if st4_path.is_file() else []
        ext_rows = (
            [r for r in csv.DictReader(ext_path.open("r", encoding="utf-8", newline="")) if r.get("dataset", "").strip() == "mvtec_ad2"]
            if ext_path.is_file()
            else []
        )
        for spec_b in AD2_LOCKED_BASELINES:
            mid = spec_b["method_id"]
            sub_b: list[dict[str, Any]] = []
            if spec_b["source_csv"] == "stage4":
                for r in st4_rows:
                    ds_cat = ("mvtec_ad2", r["category"].strip())
                    if r["model"].strip() == spec_b["model"] and ds_cat in eval_set:
                        sub_b.append({
                            "dataset": "mvtec_ad2",
                            "cls": ds_cat[1],
                            "aupro_05_pct": float(r["aupro_05_pct"]),
                            "aupro_30_pct": float(r["aupro_30_pct"]),
                            "pixel_ap_pct": float(r["pixel_ap_pct"]),
                            "image_auroc_pct": float(r["image_auroc_pct"]),
                            "shared_mib": float(spec_b["shared_mib"]),
                            "class_kib": float(r["raw_kib"]),
                        })
            else:
                for r in ext_rows:
                    ds_cat = ("mvtec_ad2", r["category"].strip())
                    if (
                        r["arm"].strip() == spec_b["arm"]
                        and r["budget"].strip() == spec_b["budget"]
                        and ds_cat in eval_set
                    ):
                        sub_b.append({
                            "dataset": "mvtec_ad2",
                            "cls": ds_cat[1],
                            "aupro_05_pct": float(r["aupro_05_pct"]),
                            "aupro_30_pct": float(r["aupro_30_pct"]),
                            "pixel_ap_pct": float(r["pixel_ap_pct"]),
                            "image_auroc_pct": float(r["image_auroc_pct"]),
                            "shared_mib": float(spec_b["shared_mib"]),
                            "class_kib": float(r["raw_kib"]),
                        })
            if not sub_b:
                continue
            agg = _aggregate_class_rows(sub_b)
            shared_mib = round(float(np.mean([r["shared_mib"] for r in sub_b])), 2)
            class_kib = round(float(np.mean([r["class_kib"] for r in sub_b])), 1)
            sota_entries.append({
                "source": "sota",
                "method_id": mid,
                "label": spec_b["label"],
                "category": spec_b["category"],
                "train_free": spec_b["train_free"],
                "shared_mib": shared_mib,
                "class_kib": class_kib,
                **agg,
                "tot_m1_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 1), 2),
                "tot_m50_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 50), 2),
                "tot_m200_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 200), 2),
                "tot_m1000_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 1000), 2),
            })
            sota_per_class_map[mid] = {
                (r["dataset"], r["cls"]): {
                    "aupro_05_pct": r["aupro_05_pct"],
                    "pixel_ap_pct": r["pixel_ap_pct"],
                    "image_auroc_pct": r["image_auroc_pct"],
                }
                for r in sub_b
            }
    elif sota_csv_path.is_file():
        sota_by_m: dict[str, list[dict[str, Any]]] = {}
        with sota_csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                mid = row["method_id"].strip()
                if mid not in SOTA_METHOD_META:
                    continue
                ds_cat = (row["dataset"].strip(), row["category"].strip())
                if ds_cat not in eval_set:
                    continue
                sota_by_m.setdefault(mid, []).append({
                    "dataset": ds_cat[0],
                    "cls": ds_cat[1],
                    "aupro_05_pct": float(row["aupro_05_pct"]),
                    "aupro_30_pct": float(row["aupro_30_pct"]),
                    "pixel_ap_pct": float(row["pixel_ap_pct"]),
                    "image_auroc_pct": float(row["image_auroc_pct"]),
                    "shared_mib": float(row["shared_bytes"]) / (1024.0 * 1024.0),
                    "class_kib": float(row["class_bytes"]) / 1024.0,
                })

        for mid, meta in SOTA_METHOD_META.items():
            sub = sota_by_m.get(mid, [])
            if not sub:
                continue
            agg = _aggregate_class_rows(sub)
            shared_mib = round(float(np.mean([r["shared_mib"] for r in sub])), 2)
            class_kib = round(float(np.mean([r["class_kib"] for r in sub])), 1)
            sota_entries.append({
                "source": "sota",
                "method_id": mid,
                "label": meta["label"],
                "category": meta["category"],
                "train_free": meta["train_free"],
                "shared_mib": shared_mib,
                "class_kib": class_kib,
                **agg,
                "tot_m1_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 1), 2),
                "tot_m50_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 50), 2),
                "tot_m200_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 200), 2),
                "tot_m1000_mib": round(compute_total_footprint_mib(shared_mib, class_kib, 1000), 2),
            })
            sota_per_class_map[mid] = {
                (r["dataset"], r["cls"]): {
                    "aupro_05_pct": r["aupro_05_pct"],
                    "pixel_ap_pct": r["pixel_ap_pct"],
                    "image_auroc_pct": r["image_auroc_pct"],
                }
                for r in sub
            }

    sota_entries.sort(key=lambda e: -e["aupro_05_pct"])

    # Pick representative top ours: best overall + best <= 256 KiB + best <= 64 KiB + top_n_ours
    best_overall = our_entries[0] if our_entries else None
    under_256 = [e for e in our_entries if e["class_kib"] <= 256.5]
    best_le256 = under_256[0] if under_256 else best_overall
    under_64 = [e for e in our_entries if e["class_kib"] <= 64.5]
    best_le64 = under_64[0] if under_64 else best_le256

    selected_ours: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for cand in [best_overall, best_le256, best_le64] + our_entries[:top_n_ours]:
        if cand is not None and cand["method_id"] not in seen_ids:
            selected_ours.append(cand)
            seen_ids.add(cand["method_id"])

    # Unified leaderboard sorted by AUPRO@5 descending
    leaderboard = sorted(selected_ours + sota_entries, key=lambda e: -e["aupro_05_pct"])
    for rank, e in enumerate(leaderboard, 1):
        e["rank"] = rank

    # Paired Head-to-Head W/T/L and Break-Even N (best_overall and best_le256 vs all 15 SOTA)
    def _head_to_head(ref_entry: dict[str, Any] | None) -> list[dict[str, Any]]:
        if ref_entry is None:
            return []
        ref_map = our_per_class_map[ref_entry["method_id"]]
        out_h2h = []
        for se in sota_entries:
            s_map = sota_per_class_map[se["method_id"]]
            common = sorted(set(ref_map.keys()) & set(s_map.keys()))
            if not common:
                continue
            d_aupro = [ref_map[c]["aupro_05_pct"] - s_map[c]["aupro_05_pct"] for c in common]
            d_pixap = [ref_map[c]["pixel_ap_pct"] - s_map[c]["pixel_ap_pct"] for c in common]
            d_iauc = [ref_map[c]["image_auroc_pct"] - s_map[c]["image_auroc_pct"] for c in common]
            arr_d = np.asarray(d_aupro, dtype=np.float64)
            delta_mean = round(float(arr_d.mean()), 2)
            if arr_d.size >= 2:
                rng = np.random.default_rng(0)
                boot_idx = rng.integers(0, arr_d.size, size=(2000, arr_d.size))
                boot_means = arr_d[boot_idx].mean(axis=1)
                ci95_lo = round(float(np.percentile(boot_means, 2.5)), 2)
                ci95_hi = round(float(np.percentile(boot_means, 97.5)), 2)
            else:
                ci95_lo, ci95_hi = delta_mean, delta_mean
            ci95_str = f"[{ci95_lo:+.2f}, {ci95_hi:+.2f}]"
            wins = sum(1 for d in d_aupro if d > tie_tol_pp)
            losses = sum(1 for d in d_aupro if d < -tie_tol_pp)
            ties = len(d_aupro) - wins - losses
            be_str, be_n = compute_breakeven_n(
                ref_entry["shared_mib"], ref_entry["class_kib"],
                se["shared_mib"], se["class_kib"],
            )
            out_h2h.append({
                "sota_id": se["method_id"],
                "sota_label": se["label"],
                "sota_aupro_05": se["aupro_05_pct"],
                "delta_aupro_05_pp": delta_mean,
                "ci95_lo": ci95_lo,
                "ci95_hi": ci95_hi,
                "ci95_str": ci95_str,
                "delta_pixel_ap_pp": round(float(np.mean(d_pixap)), 2),
                "delta_image_auroc_pp": round(float(np.mean(d_iauc)), 2),
                "wtl": f"{wins}/{ties}/{losses}",
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "sota_shared_mib": se["shared_mib"],
                "sota_class_kib": se["class_kib"],
                "breakeven_str": be_str,
                "breakeven_n": be_n,
            })
        return out_h2h

    # Parity check for dinov2_s14 mid glob_comp_64k vs locked dinov2s_16k_dev27_per_class.csv (s14_lasq_full)
    parity_s14: dict[str, Any] = {}
    if dinov2s_csv_path.is_file():
        ref_s14: dict[tuple[str, str], float] = {}
        with dinov2s_csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row["arm"].strip() == "s14_lasq_full":
                    ds_cat = (row["dataset"].strip(), row["cls"].strip())
                    if ds_cat in eval_set:
                        ref_s14[ds_cat] = float(row["aupro_05_pct"])
        obs_rows = [
            r for r in our_rows
            if r["backbone"] == "dinov2_s14" and r["block_mode"] == "mid"
            and r["res_combo"] == "2s_low_hi" and r["arm"] == "glob_comp_64k"
        ]
        if ref_s14 and obs_rows:
            obs_map = {(r["dataset"], r["cls"]): float(r["aupro_05_pct"]) for r in obs_rows}
            common = sorted(set(ref_s14.keys()) & set(obs_map.keys()))
            if common:
                obs_mean = float(np.mean([obs_map[c] for c in common]))
                ref_mean = float(np.mean([ref_s14[c] for c in common]))
                parity_s14 = {
                    "n_matched": len(common),
                    "observed_aupro_05": round(obs_mean, 3),
                    "locked_s14_lasq_full_aupro_05": round(ref_mean, 3),
                    "delta_pp": round(obs_mean - ref_mean, 3),
                    "per_class": {
                        f"{ds}/{c}": {
                            "obs": round(obs_map[(ds, c)], 2),
                            "ref": round(ref_s14[(ds, c)], 2),
                            "delta_pp": round(obs_map[(ds, c)] - ref_s14[(ds, c)], 2),
                        }
                        for ds, c in common
                    },
                }

    return {
        "eval_classes": [f"{ds}/{c}" for ds, c in eval_classes],
        "baseline_source": baseline_source,
        "n_sota_matched": len(sota_entries),
        "best_overall": best_overall,
        "best_le256": best_le256,
        "best_le64": best_le64,
        "leaderboard": leaderboard,
        "all_ours": our_entries,
        "sota_entries": sota_entries,
        "h2h_best_overall": _head_to_head(best_overall),
        "h2h_best_le256": _head_to_head(best_le256),
        "parity_dinov2_s14": parity_s14,
        "our_per_class_aupro5": {
            mid: {f"{ds}/{c}": round(vals["aupro_05_pct"], 2) for (ds, c), vals in cmap.items()}
            for mid, cmap in our_per_class_map.items()
        },
        "sota_per_class_aupro5": {
            mid: {f"{ds}/{c}": round(vals["aupro_05_pct"], 2) for (ds, c), vals in cmap.items()}
            for mid, cmap in sota_per_class_map.items()
        },
    }


def write_pilot_reports(
    out_dir: Path,
    rows: list[dict[str, Any]],
    *,
    stage: str,
    wall_s: float,
    errors: dict[str, str] | None = None,
    hw_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write per_class.csv, sota_leaderboard.csv, summary.json, and rich summary.md."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) per_class.csv
    with (out_dir / "per_class.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PER_CLASS_CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in PER_CLASS_CSV_COLS})

    sota_cmp = build_sota_comparison(rows) if rows else {
        "eval_classes": [], "baseline_source": "data/sota_lowmem/sota_lowmem_per_class.csv",
        "n_sota_matched": 0, "leaderboard": [],
        "all_ours": [], "sota_entries": [], "h2h_best_overall": [], "h2h_best_le256": [],
        "best_overall": None, "best_le256": None, "best_le64": None, "parity_dinov2_s14": {},
        "our_per_class_aupro5": {}, "sota_per_class_aupro5": {},
    }

    # 2) sota_leaderboard.csv
    lb_cols = [
        "rank", "source", "method_id", "label", "category", "train_free", "n_classes",
        "aupro_05_pct", "mvtec_ad_aupro_05", "visa_aupro_05",
        "aupro_30_pct", "pixel_ap_pct", "image_auroc_pct",
        "Hard-2_aupro_05", "Med-2_aupro_05", "Easy-2_aupro_05",
        "shared_mib", "class_kib", "tot_m1_mib", "tot_m50_mib", "tot_m200_mib", "tot_m1000_mib",
    ]
    with (out_dir / "sota_leaderboard.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=lb_cols)
        w.writeheader()
        for e in sota_cmp["leaderboard"]:
            w.writerow({c: e.get(c, "") for c in lb_cols})

    # 3) Spectrum k_top/D audit & 4/3/2-bit Prop. 1 telemetry
    spec_groups: dict[tuple[str, str], list[float]] = {}
    prop1_groups: dict[int, list[dict[str, float]]] = {}
    for r in rows:
        if r["family"] == "global" and r["arm"] == "glob_comp_64k":
            spec_groups.setdefault((r["backbone"], r["block_mode"]), []).append(float(r["k_top_frac"]))
        b = int(r["bits"])
        if b in (4, 3, 2):
            prop1_groups.setdefault(b, []).append({
                "delta": float(r["delta_spec_norm"]),
                "dlt1": float(r["prop1_delta_lt_1_frac"]),
                "pass": float(r["prop1_bound_pass_frac"]),
                "ratio": float(r["build_energy_ratio"]),
            })

    spectrum_audit = {
        f"{bk}::{bm}": {
            "mean_k_top_over_D": round(float(np.mean(vs)), 4),
            "min_k_top_over_D": round(float(np.min(vs)), 4),
            "max_k_top_over_D": round(float(np.max(vs)), 4),
        }
        for (bk, bm), vs in sorted(spec_groups.items())
    }
    prop1_telemetry = {
        f"{b}bit": {
            "n_evals": len(vs),
            "pct_delta_lt_1": round(100.0 * float(np.mean([x["dlt1"] for x in vs])), 2),
            "max_delta_spec_norm": round(float(np.max([x["delta"] for x in vs])), 4),
            "prop1_bound_pass_pct": round(100.0 * float(np.mean([x["pass"] for x in vs])), 2),
            "mean_build_energy_ratio": round(float(np.mean([x["ratio"] for x in vs])), 4),
        }
        for b, vs in sorted(prop1_groups.items(), reverse=True)
    }

    # Compact per-backbone ranking across ALL evaluated configurations (not truncated by top_n_ours)
    backbone_ranking: list[dict[str, Any]] = []
    seen_bk: set[str] = set()
    for e in sota_cmp["all_ours"]:
        bk = e["backbone"]
        if bk not in seen_bk:
            seen_bk.add(bk)
            backbone_ranking.append({
                "backbone": bk,
                "best_aupro_05_pct": e["aupro_05_pct"],
                "best_arm": e["arm"],
                "best_block_mode": e["block_mode"],
                "best_res_combo": e["res_combo"],
                "shared_mib": e["shared_mib"],
                "class_kib": e["class_kib"],
            })

    summary = {
        "stage": stage,
        "wall_min": round(wall_s / 60.0, 2),
        "n_rows": len(rows),
        "eval_classes": sota_cmp["eval_classes"],
        "n_sota_matched": sota_cmp["n_sota_matched"],
        "backbone_ranking": backbone_ranking,
        "best_overall": sota_cmp["best_overall"],
        "best_le256": sota_cmp["best_le256"],
        "best_le64": sota_cmp["best_le64"],
        "leaderboard": sota_cmp["leaderboard"],
        "h2h_best_overall": sota_cmp["h2h_best_overall"],
        "h2h_best_le256": sota_cmp["h2h_best_le256"],
        "parity_dinov2_s14": sota_cmp["parity_dinov2_s14"],
        "spectrum_audit": spectrum_audit,
        "prop1_telemetry": prop1_telemetry,
        "hw_benchmark": hw_rows or [],
        "errors": errors or {},
        "env": {"python": platform.python_version(), "torch": torch.__version__},
    }
    atomic_write_json(out_dir / "summary.json", summary)

    # 4) Rich summary.md
    def _fmt(v: Any, dec: int = 2) -> str:
        return "-" if v is None or v == "" else f"{float(v):.{dec}f}"

    md: list[str] = [
        f"# Ultra-Lightweight Local Subspace AD — `{stage}` Summary",
        f"- Wall time: **{summary['wall_min']} min** | Rows: **{len(rows)}** | Classes ({len(sota_cmp['eval_classes'])}): `{', '.join(sota_cmp['eval_classes'])}`",
        f"- Matched locked baselines: **{sota_cmp['n_sota_matched']}** (from `{sota_cmp.get('baseline_source', 'data/sota_lowmem/sota_lowmem_per_class.csv')}`)",
    ]
    if errors:
        md.append(f"- Backbone errors isolated ({len(errors)}): `{list(errors.keys())}`")

    eval_datasets = {cls_str.split("/", 1)[0] for cls_str in sota_cmp["eval_classes"]}
    is_ad2 = eval_datasets == {"mvtec_ad2"}
    lb_title = (
        f"## 1. Unified MVTec AD 2 Public Leaderboard ({sota_cmp['n_sota_matched']} Locked Baselines)"
        if is_ad2
        else "## 1. Unified 15-SOTA Leaderboard (Macro & Tier Breakdown)"
    )
    ref_tag = f"{sota_cmp['n_sota_matched']} Locked AD2 Baselines" if is_ad2 else "15 SOTA"

    md += [
        "",
        lb_title,
        "| Rank | Method | Type | TF? | AUPRO@5 | AUPRO@30 | PixAP | I-AUC | Hard-2 | Med-2 | Easy-2 | Shared (MiB) | Class (KiB) |",
        "| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for e in sota_cmp["leaderboard"]:
        bold = "**" if e["source"] == "ours" else ""
        md.append(
            f"| {e['rank']} | {bold}{e['label']}{bold} | {e['category']} | {e['train_free']} | "
            f"{bold}{e['aupro_05_pct']:.2f}{bold} | {e['aupro_30_pct']:.2f} | {e['pixel_ap_pct']:.2f} | "
            f"{e['image_auroc_pct']:.2f} | {_fmt(e.get('Hard-2_aupro_05'))} | "
            f"{_fmt(e.get('Med-2_aupro_05'))} | {_fmt(e.get('Easy-2_aupro_05'))} | "
            f"{e['shared_mib']:.2f} | {e['class_kib']:.1f} |"
        )

    if "mvtec_ad" in eval_datasets and "visa" in eval_datasets:
        md += [
            "",
            "### Dataset Split Breakdown (MVTec AD vs VisA vs Combined)",
            "| Rank | Method | MVTec AUPRO@5 | VisA AUPRO@5 | Combined AUPRO@5 | PixAP | I-AUC | Shared (MiB) | Class (KiB) |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for e in sota_cmp["leaderboard"]:
            bold = "**" if e["source"] == "ours" else ""
            md.append(
                f"| {e['rank']} | {bold}{e['label']}{bold} | {_fmt(e.get('mvtec_ad_aupro_05'))} | "
                f"{_fmt(e.get('visa_aupro_05'))} | {bold}{e['aupro_05_pct']:.2f}{bold} | "
                f"{e['pixel_ap_pct']:.2f} | {e['image_auroc_pct']:.2f} | "
                f"{e['shared_mib']:.2f} | {e['class_kib']:.1f} |"
            )

    if eval_datasets == {"mvtec_ad2"} and sota_cmp["leaderboard"]:
        ad2_cats = [c.split("/", 1)[1] for c in sota_cmp["eval_classes"]]
        md += [
            "",
            "### MVTec AD 2 Public Per-Class AUPRO@5 Breakdown",
            "| Rank | Method | " + " | ".join(ad2_cats) + " | Mean |",
            "| ---: | :--- | " + " | ".join(["---:"] * len(ad2_cats)) + " | ---: |",
        ]
        our_pc = sota_cmp.get("our_per_class_aupro5", {})
        sota_pc = sota_cmp.get("sota_per_class_aupro5", {})
        for e in sota_cmp["leaderboard"]:
            bold = "**" if e["source"] == "ours" else ""
            pc_map = our_pc.get(e["method_id"], {}) if e["source"] == "ours" else sota_pc.get(e["method_id"], {})
            vals_s = " | ".join(_fmt(pc_map.get(f"mvtec_ad2/{c}")) for c in ad2_cats)
            md.append(f"| {e['rank']} | {bold}{e['label']}{bold} | {vals_s} | {bold}{e['aupro_05_pct']:.2f}{bold} |")

    def _append_h2h_table(title: str, h2h_rows: list[dict[str, Any]]) -> None:
        md.extend([
            "",
            title,
            "| SOTA Baseline | SOTA AUPRO@5 | ΔAUPRO@5 | 95% CI | ΔPixAP | ΔI-AUC | W/T/L | Break-Even N |",
            "| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- |",
        ])
        for h in h2h_rows:
            ci_str = h.get("ci95_str") or f"[{h.get('ci95_lo', 0.0):+.2f}, {h.get('ci95_hi', 0.0):+.2f}]"
            md.append(
                f"| {h['sota_label']} | {h['sota_aupro_05']:.2f} | {h['delta_aupro_05_pp']:+.2f} | "
                f"{ci_str} | {h['delta_pixel_ap_pp']:+.2f} | {h['delta_image_auroc_pp']:+.2f} | "
                f"{h['wtl']} | {h['breakeven_str']} |"
            )

    best_ov = sota_cmp["best_overall"]
    best_256 = sota_cmp["best_le256"]
    if best_ov and sota_cmp["h2h_best_overall"]:
        _append_h2h_table(
            f"## 2. Paired Head-to-Head & Break-Even N — Best Overall (`{best_ov['label']}` vs {ref_tag})",
            sota_cmp["h2h_best_overall"],
        )
    if best_256 and sota_cmp["h2h_best_le256"] and (best_ov is None or best_256["method_id"] != best_ov["method_id"]):
        _append_h2h_table(
            f"### 2b. Paired Head-to-Head & Break-Even N — Best ≤256 KiB (`{best_256['label']}` vs {ref_tag})",
            sota_cmp["h2h_best_le256"],
        )

    md += [
        "",
        "## 3. Multi-SKU Total Footprint (MiB at M = 1, 50, 200, 1000)",
        "| Method | Shared (MiB) | Class (KiB) | M=1 | M=50 | M=200 | M=1,000 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for e in sota_cmp["leaderboard"]:
        md.append(
            f"| {e['label']} | {e['shared_mib']:.2f} | {e['class_kib']:.1f} | "
            f"{e['tot_m1_mib']:.1f} | {e['tot_m50_mib']:.1f} | {e['tot_m200_mib']:.1f} | {e['tot_m1000_mib']:.1f} |"
        )

    if spectrum_audit:
        md += [
            "",
            "## 4. Spectrum Audit (`k_top / D` at 99% Variance)",
            "| Backbone :: Block Mode | Mean `k_top/D` | Min | Max |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for k_s, st in spectrum_audit.items():
            md.append(f"| `{k_s}` | {st['mean_k_top_over_D']:.3f} | {st['min_k_top_over_D']:.3f} | {st['max_k_top_over_D']:.3f} |")

    if prop1_telemetry:
        md += [
            "",
            "## 5. 4/3/2-Bit LDCT-GPTQ Proposition 1 Telemetry",
            "| Bit-Width | Evals | `% ||Δ||_2 < 1` | Max `||Δ||_2` | Prop. 1 Pass % | Mean Energy Ratio |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for b_lbl, pt in prop1_telemetry.items():
            md.append(
                f"| `{b_lbl}` | {pt['n_evals']} | {pt['pct_delta_lt_1']:.1f}% | "
                f"{pt['max_delta_spec_norm']:.4f} | {pt['prop1_bound_pass_pct']:.1f}% | "
                f"{pt['mean_build_energy_ratio']:.3f}x |"
            )

    if sota_cmp["parity_dinov2_s14"]:
        p = sota_cmp["parity_dinov2_s14"]
        md += [
            "",
            "## 6. `dinov2_s14` Parity Check vs Locked `dinov2s_16k_dev27_per_class.csv`",
            f"- Matched classes: **{p['n_matched']}** | Observed `glob_comp_64k`: **{p['observed_aupro_05']:.3f}%** "
            f"| Locked `s14_lasq_full`: **{p['locked_s14_lasq_full_aupro_05']:.3f}%** | Delta: **{p['delta_pp']:+.3f} pp**",
        ]

    atomic_write_text(out_dir / "summary.md", "\n".join(md) + "\n")
    return summary


# ==============================================================================
# 7. Auto-Parallel T4x2 Orchestration & Fast CPU Smoke Test
# ==============================================================================
def _collect_checkpoint_rows(out_dir: Path, stage: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ckpt_root = out_dir / "checkpoints" / stage
    if ckpt_root.is_dir():
        for p in sorted(ckpt_root.rglob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            rows.extend(data.get("rows", []))
    return rows


def run_smoke_test(out_dir: Path) -> int:
    """Fast synthetic CPU end-to-end test (< 5s, zero network) verifying screen, res_sweep, & 15-SOTA."""
    t0 = perf_counter()
    dev = torch.device("cpu")
    torch.manual_seed(42)

    n_train, n_test = 6, 4
    eval_hw = (64, 64)
    # Synthetic Pilot-6 names so build_sota_comparison matches all 15 locked SOTA baselines on real CSV!
    synth_classes = list(PILOT6_CLASSES)
    labels = np.array([0] * (n_test // 2) + [1] * (n_test - n_test // 2), dtype=np.int64)
    masks = np.zeros((n_test, eval_hw[0], eval_hw[1]), dtype=bool)
    masks[n_test // 2 :, 4:16, 4:16] = True

    def _make_synth_tokens(dim: int, n_img: int, n_patches: int, with_defect: bool, seed_off: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(100 + seed_off)
        centers = torch.randn((4, dim), generator=g) * 1.5
        low_rank = torch.linalg.qr(torch.randn((dim, max(4, dim // 6)), generator=g), mode="reduced")[0]
        out = torch.empty((n_img, n_patches, dim), dtype=torch.float16)
        for i in range(n_img):
            cid = torch.randint(0, 4, (n_patches,), generator=g)
            z = (
                centers[cid]
                + (torch.randn((n_patches, low_rank.shape[1]), generator=g) @ low_rank.T) * 0.35
                + torch.randn((n_patches, dim), generator=g) * 0.05
            )
            if with_defect and i >= n_img // 2:
                z[0 : max(1, n_patches // 8)] += torch.randn((max(1, n_patches // 8), dim), generator=g) * 1.8
            out[i] = z.half()
        return out

    # 1) Screen smoke test across all 6 Pilot-6 classes and all 22 screen arms
    screen_arms = make_screen_arms()
    req_ks_s = sorted(set(int(a["k"]) for a in screen_arms))
    screen_rows: list[dict[str, Any]] = []
    ev_shared = ExtendedLocalization(masks).on_device(dev)

    dim_s = 24
    for c_i, (ds, cat) in enumerate(synth_classes):
        tr_lo = _make_synth_tokens(dim_s, n_train, 16, False, c_i * 10 + 1)
        tr_hi = _make_synth_tokens(dim_s, n_train, 25, False, c_i * 10 + 2)
        te_lo = _make_synth_tokens(dim_s, n_test, 16, True, c_i * 10 + 3)
        te_hi = _make_synth_tokens(dim_s, n_test, 25, True, c_i * 10 + 4)

        fit_lo = fit_simple_local_scale(tr_lo, ks=req_ks_s, min_cluster_size=2, n_kmeans=80, seed=0, device=dev)
        fit_hi = fit_simple_local_scale(tr_hi, ks=req_ks_s, min_cluster_size=2, n_kmeans=120, seed=0, device=dev)
        rows = evaluate_arms_on_class(
            stage="screen",
            backbone="dinov3_t16_eupe",
            block_mode="mid",
            res_combo="2s_low_hi",
            res_px="448+896",
            dataset=ds,
            cls_name=cat,
            shared_mib=11.0,
            labels=labels,
            masks=masks,
            n_train=n_train,
            n_test=n_test,
            scale_fits=[fit_lo, fit_hi],
            test_tokens=[te_lo, te_hi],
            arms=screen_arms,
            device=dev,
            evaluator=ev_shared,
            eval_size=eval_hw,
        )
        screen_rows.extend(rows)

    screen_summary = write_pilot_reports(out_dir / "screen", screen_rows, stage="screen", wall_s=perf_counter() - t0)
    assert screen_summary["n_sota_matched"] == 15, f"Expected 15 SOTA matched, got {screen_summary['n_sota_matched']}"
    assert len(screen_rows) == len(synth_classes) * len(screen_arms)

    # 2) Res-sweep smoke test across 4 resolution levels -> all 8 RES_COMBOS
    rs_arms = make_res_sweep_arms()
    req_ks_r = sorted(set(int(a["k"]) for a in rs_arms))
    dim_r = 24
    level_patches = (9, 16, 25, 36)
    lv_fits = [
        fit_simple_local_scale(
            _make_synth_tokens(dim_r, n_train, p, False, 500 + li),
            ks=req_ks_r, min_cluster_size=2, n_kmeans=80, seed=0, device=dev,
        )
        for li, p in enumerate(level_patches)
    ]
    lv_tests = [_make_synth_tokens(dim_r, n_test, p, True, 600 + li) for li, p in enumerate(level_patches)]
    lv_caches = [SimpleCholeskyCache(dim_r, dev) for _ in level_patches]
    rs_rows: list[dict[str, Any]] = []
    for combo_name, lv_idxs in RES_COMBOS.items():
        rs_rows.extend(
            evaluate_arms_on_class(
                stage="res_sweep",
                backbone="dinov3_t16_eupe",
                block_mode="mid",
                res_combo=combo_name,
                res_px="+".join(str(LIGHTWEIGHT_BACKBONES["dinov3_t16_eupe"]["res_levels"][i]) for i in lv_idxs),
                dataset="mvtec_ad",
                cls_name="cable",
                shared_mib=11.0,
                labels=labels,
                masks=masks,
                n_train=n_train,
                n_test=n_test,
                scale_fits=[lv_fits[i] for i in lv_idxs],
                test_tokens=[lv_tests[i] for i in lv_idxs],
                arms=rs_arms,
                device=dev,
                caches=[lv_caches[i] for i in lv_idxs],
                evaluator=ev_shared,
                eval_size=eval_hw,
            )
        )

    rs_summary = write_pilot_reports(out_dir / "res_sweep", rs_rows, stage="res_sweep", wall_s=perf_counter() - t0)
    assert len(rs_rows) == len(RES_COMBOS) * len(rs_arms)
    assert rs_summary["n_sota_matched"] == 15
    assert len(rs_summary["backbone_ranking"]) == 1

    # 3) Refine-local smoke test across 1s_mid and 2s_mid_hi (Fix #1 A/B + Dual-Local)
    ref_arms = make_refine_local_arms()
    ref_rows: list[dict[str, Any]] = []
    for combo_name, lv_idxs in REFINE_COMBOS.items():
        actual_lvs = [REFINE_LEVEL_INDICES[i] for i in lv_idxs]
        ref_rows.extend(
            evaluate_arms_on_class(
                stage="refine_local",
                backbone="dinov3_s16",
                block_mode="mid",
                res_combo=combo_name,
                res_px="+".join(str(LIGHTWEIGHT_BACKBONES["dinov3_s16"]["res_levels"][i]) for i in actual_lvs),
                dataset="mvtec_ad",
                cls_name="cable",
                shared_mib=41.2,
                labels=labels,
                masks=masks,
                n_train=n_train,
                n_test=n_test,
                scale_fits=[lv_fits[i] for i in actual_lvs],
                test_tokens=[lv_tests[i] for i in actual_lvs],
                arms=ref_arms,
                device=dev,
                caches=[lv_caches[i] for i in actual_lvs],
                evaluator=ev_shared,
                eval_size=eval_hw,
            )
        )
    ref_summary = write_pilot_reports(out_dir / "refine_local", ref_rows, stage="refine_local", wall_s=perf_counter() - t0)
    expected_ref = sum(1 for a in ref_arms if not a["multiscale_only"]) + len(ref_arms)
    assert len(ref_rows) == expected_ref, f"Expected {expected_ref} refine_local rows, got {len(ref_rows)}"
    assert ref_summary["n_sota_matched"] == 15
    assert ref_summary["backbone_ranking"][0]["backbone"] == "dinov3_s16"

    # 4) Dev-27 final smoke test across multi-dataset classes (1 MVTec + 1 VisA) with exact 9 arms/class
    dev27_arms = make_dev27_final_arms()
    dev27_classes = [("mvtec_ad", "cable"), ("visa", "pcb3")]
    dev27_rows: list[dict[str, Any]] = []
    for ds_d, cat_d in dev27_classes:
        for combo_name, lv_idxs in REFINE_COMBOS.items():
            actual_lvs = [REFINE_LEVEL_INDICES[i] for i in lv_idxs]
            dev27_rows.extend(
                evaluate_arms_on_class(
                    stage="dev27_final",
                    backbone="dinov3_sp16",
                    block_mode="mid",
                    res_combo=combo_name,
                    res_px="+".join(str(LIGHTWEIGHT_BACKBONES["dinov3_sp16"]["res_levels"][i]) for i in actual_lvs),
                    dataset=ds_d,
                    cls_name=cat_d,
                    shared_mib=55.1,
                    labels=labels,
                    masks=masks,
                    n_train=n_train,
                    n_test=n_test,
                    scale_fits=[lv_fits[i] for i in actual_lvs],
                    test_tokens=[lv_tests[i] for i in actual_lvs],
                    arms=dev27_arms,
                    device=dev,
                    caches=[lv_caches[i] for i in actual_lvs],
                    evaluator=ev_shared,
                    eval_size=eval_hw,
                )
            )
    dev27_summary = write_pilot_reports(out_dir / "dev27_final", dev27_rows, stage="dev27_final", wall_s=perf_counter() - t0)
    assert len(dev27_rows) == len(dev27_classes) * 9, f"Expected {len(dev27_classes) * 9} dev27_final rows, got {len(dev27_rows)}"
    assert dev27_summary["n_sota_matched"] == 15
    assert dev27_summary["best_overall"]["mvtec_ad_aupro_05"] is not None
    assert dev27_summary["best_overall"]["visa_aupro_05"] is not None
    assert all("ci95_lo" in h and "ci95_hi" in h and "ci95_str" in h for h in dev27_summary["h2h_best_overall"])
    assert all("ci95_lo" in h and "ci95_hi" in h and "ci95_str" in h for h in dev27_summary["h2h_best_le256"])

    # 5) MVTec AD 2 public blind smoke test across all 8 AD2 classes with frozen Dev-27 9-arm suite
    from experiments.datasets.mvtec_ad2 import MVTEC_AD2_CATEGORIES

    ad2_rows: list[dict[str, Any]] = []
    for cat_a in MVTEC_AD2_CATEGORIES:
        for combo_name, lv_idxs in REFINE_COMBOS.items():
            actual_lvs = [REFINE_LEVEL_INDICES[i] for i in lv_idxs]
            ad2_rows.extend(
                evaluate_arms_on_class(
                    stage="ad2_public",
                    backbone="dinov3_sp16",
                    block_mode="mid",
                    res_combo=combo_name,
                    res_px="+".join(str(LIGHTWEIGHT_BACKBONES["dinov3_sp16"]["res_levels"][i]) for i in actual_lvs),
                    dataset="mvtec_ad2",
                    cls_name=cat_a,
                    shared_mib=54.7,
                    labels=labels,
                    masks=masks,
                    n_train=n_train,
                    n_test=n_test,
                    scale_fits=[lv_fits[i] for i in actual_lvs],
                    test_tokens=[lv_tests[i] for i in actual_lvs],
                    arms=dev27_arms,
                    device=dev,
                    caches=[lv_caches[i] for i in actual_lvs],
                    evaluator=ev_shared,
                    eval_size=eval_hw,
                )
            )
    ad2_summary = write_pilot_reports(out_dir / "ad2_public", ad2_rows, stage="ad2_public", wall_s=perf_counter() - t0)
    assert len(ad2_rows) == len(MVTEC_AD2_CATEGORIES) * 9, f"Expected {len(MVTEC_AD2_CATEGORIES) * 9} ad2_public rows, got {len(ad2_rows)}"
    assert ad2_summary["n_sota_matched"] == len(AD2_LOCKED_BASELINES), f"Expected {len(AD2_LOCKED_BASELINES)} AD2 baselines matched, got {ad2_summary['n_sota_matched']}"
    assert all("ci95_str" in h for h in ad2_summary["h2h_best_overall"])

    # 6) Complement-PPCA & Bounded Local smoke test on 2 AD2 classes (18 arms on 2s_mid_hi)
    ppca_arms = make_ppca_pilot_arms()
    ppca_rows: list[dict[str, Any]] = []
    for cat_a in MVTEC_AD2_CATEGORIES[:2]:
        actual_lvs = [REFINE_LEVEL_INDICES[i] for i in REFINE_COMBOS["2s_mid_hi"]]
        ppca_rows.extend(
            evaluate_arms_on_class(
                stage="ppca_pilot",
                backbone="dinov3_sp16",
                block_mode="mid",
                res_combo="2s_mid_hi",
                res_px="+".join(str(LIGHTWEIGHT_BACKBONES["dinov3_sp16"]["res_levels"][i]) for i in actual_lvs),
                dataset="mvtec_ad2",
                cls_name=cat_a,
                shared_mib=54.7,
                labels=labels,
                masks=masks,
                n_train=n_train,
                n_test=n_test,
                scale_fits=[lv_fits[i] for i in actual_lvs],
                test_tokens=[lv_tests[i] for i in actual_lvs],
                arms=ppca_arms,
                device=dev,
                caches=[lv_caches[i] for i in actual_lvs],
                evaluator=ev_shared,
                eval_size=eval_hw,
            )
        )
    assert len(ppca_rows) == 2 * len(ppca_arms), f"Expected {2 * len(ppca_arms)} ppca_pilot rows, got {len(ppca_rows)}"

    print(
        f"[SMOKE-TEST] PASS in {perf_counter() - t0:.2f}s | "
        f"screen={len(screen_rows)}, res_sweep={len(rs_rows)}, refine_local={len(ref_rows)}, "
        f"dev27_final={len(dev27_rows)}, ad2_public={len(ad2_rows)}, ppca_pilot={len(ppca_rows)} rows, "
        f"15 Dev-27 SOTA + {ad2_summary['n_sota_matched']} AD2 baselines matched -> {out_dir}",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ultra-Lightweight Local Subspace AD Pilot Runner & 15-SOTA Comparator")
    p.add_argument("--stage", choices=("screen", "res_sweep", "refine_local", "dev27_final", "ad2_public", "ppca_pilot", "bench_hw"), default="screen")
    p.add_argument("--pilot", choices=("pilot6", "pilot8", "dev27", "ad2_public"), default="pilot6")
    p.add_argument("--categories", type=str, default="", help="Optional comma-separated classes (e.g. cable,pcb3 or can,walnuts)")
    p.add_argument("--backbones", type=str, default="", help="Optional comma-separated backbone aliases")
    p.add_argument("--block-mode", type=str, default="mid", choices=("mid", "mid_late", "late"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--ad2-root", type=Path, default=None, help="Optional explicit path to MVTec AD 2 root or archive")
    p.add_argument("--ad2-url", type=str, default="", help="Optional direct URL or Google Drive link/ID for MVTec AD 2 archive")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--auto-upgrade-timm", action="store_true", default=IS_KAGGLE)
    p.add_argument("--no-auto-upgrade-timm", dest="auto_upgrade_timm", action="store_false")
    p.add_argument("--gpu-id", type=int, default=-1, help="-1 = auto T4x2 orchestrator; >=0 = single GPU worker")
    p.add_argument("--smoke-test", action="store_true", help="Fast synthetic CPU end-to-end test (< 5s)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke_test:
        return run_smoke_test(args.out_dir)

    t_wall = perf_counter()
    backbones = resolve_backbones(args.stage, args.backbones)
    ensure_timm_for_backbones(backbones, auto_upgrade=bool(args.auto_upgrade_timm))

    if args.stage == "bench_hw":
        run_bench_hw(backbones, args.out_dir)
        return 0

    pilot_choice = "ad2_public" if (args.stage == "ad2_public" and not args.categories.strip()) else args.pilot
    tasks = resolve_categories(pilot_choice, args.categories)
    datasets_needed = sorted({ds for ds, _ in tasks})

    # Ensure requested datasets (MVTec AD, VisA, and/or MVTec AD 2) are present
    from experiments.datasets.mvtec_ad2 import ensure_mvtec_ad2_dataset
    from experiments.datasets.mvtec_visa import ensure_official_dataset

    search_roots = [
        INPUT_ROOT,
        Path("/tmp/sc203_dev27_data"),
        Path("/tmp/sc203_ad2_data"),
        Path("./datasets"),
        Path.cwd(),
        Path.cwd().parent,
    ]
    roots: dict[str, Path] = {}
    for ds in datasets_needed:
        if ds == "mvtec_ad2":
            roots[ds] = ensure_mvtec_ad2_dataset(
                dest_root=Path("/tmp/sc203_ad2_data"),
                search_existing=search_roots,
                ad2_root=args.ad2_root,
                ad2_url=args.ad2_url,
            )
        else:
            roots[ds] = ensure_official_dataset(ds, dest_root=Path("/tmp/sc203_dev27_data"), search_existing=search_roots)

    # Auto-parallel Kaggle T4x2 orchestration: shard backbones (LPT-weighted) or classes across 2 GPUs
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if args.gpu_id == -1 and n_gpus >= 2 and (len(backbones) >= 2 or len(tasks) >= 2):
        print(f"[ORCHESTRATOR] Detected {n_gpus} GPUs -> launching 2 parallel workers ...", flush=True)
        procs: list[subprocess.Popen] = []
        ad2_extra: list[str] = []
        if "mvtec_ad2" in roots:
            ad2_extra += ["--ad2-root", str(roots["mvtec_ad2"])]
        elif args.ad2_root is not None:
            ad2_extra += ["--ad2-root", str(args.ad2_root)]
        if args.ad2_url.strip():
            ad2_extra += ["--ad2-url", args.ad2_url.strip()]

        if len(backbones) >= 2:
            # LPT-balance backbones by approximate compute weight (FP16 MiB * hi_side^2)
            def _bk_weight(b: str) -> float:
                sp = LIGHTWEIGHT_BACKBONES[b]
                hi = float(sp["res_levels"][2])
                return float(sp["fp16_mib"]) * (hi / 512.0) ** 2

            shards_bk: list[list[str]] = [[], []]
            bk_loads = [0.0, 0.0]
            for bk in sorted(backbones, key=_bk_weight, reverse=True):
                bi = 0 if bk_loads[0] <= bk_loads[1] else 1
                shards_bk[bi].append(bk)
                bk_loads[bi] += _bk_weight(bk)
            for gid in (0, 1):
                if not shards_bk[gid]:
                    continue
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--stage", args.stage,
                    "--pilot", pilot_choice,
                    "--backbones", ",".join(shards_bk[gid]),
                    "--block-mode", args.block_mode,
                    "--batch-size", str(args.batch_size),
                    "--workers", str(args.workers),
                    "--out-dir", str(args.out_dir),
                    "--gpu-id", str(gid),
                    "--no-auto-upgrade-timm",
                    *ad2_extra,
                ]
                if args.categories:
                    cmd += ["--categories", args.categories]
                if args.no_resume:
                    cmd.append("--no-resume")
                procs.append(subprocess.Popen(cmd))
        else:
            # 1 backbone, shard classes by LPT image count
            bins: list[list[tuple[str, str]]] = [[], []]
            loads = [0, 0]
            for item in sorted(tasks, key=lambda t: IMG_WEIGHTS.get(t, 500), reverse=True):
                bi = 0 if loads[0] <= loads[1] else 1
                bins[bi].append(item)
                loads[bi] += IMG_WEIGHTS.get(item, 500)
            for gid in (0, 1):
                if not bins[gid]:
                    continue
                cat_str = ",".join(f"{ds}:{c}" for ds, c in bins[gid])
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--stage", args.stage,
                    "--pilot", pilot_choice,
                    "--categories", cat_str,
                    "--backbones", ",".join(backbones),
                    "--block-mode", args.block_mode,
                    "--batch-size", str(args.batch_size),
                    "--workers", str(args.workers),
                    "--out-dir", str(args.out_dir),
                    "--gpu-id", str(gid),
                    "--no-auto-upgrade-timm",
                    *ad2_extra,
                ]
                if args.no_resume:
                    cmd.append("--no-resume")
                procs.append(subprocess.Popen(cmd))

        rcs = [p.wait() for p in procs]
        if any(rc != 0 for rc in rcs):
            print(f"[ORCHESTRATOR] WARNING: worker exit codes {rcs}", flush=True)

        # Merge checkpoints & write final report
        errors: dict[str, str] = {}
        err_dir = args.out_dir / "errors"
        if err_dir.is_dir():
            for ep in sorted(err_dir.glob("*.json")):
                errors.update(json.loads(ep.read_text(encoding="utf-8")))
        all_rows = _collect_checkpoint_rows(args.out_dir, args.stage)
        write_pilot_reports(args.out_dir, all_rows, stage=args.stage, wall_s=perf_counter() - t_wall, errors=errors)
        return 0

    # Single-device worker execution
    if torch.cuda.is_available():
        gid = max(args.gpu_id, 0)
        device = torch.device(f"cuda:{gid}")
        torch.cuda.set_device(device)
        tag = f"[GPU{gid}]"
    else:
        device = torch.device("cpu")
        tag = "[CPU]"

    worker_tmp = DEFAULT_TMP_DIR / f"worker_{max(args.gpu_id, 0)}"
    errors: dict[str, str] = {}
    for bk in backbones:
        try:
            if args.stage == "screen":
                _run_screen_for_backbone(
                    bk, tasks, roots, args.out_dir, worker_tmp, device,
                    batch_size=args.batch_size, workers=args.workers,
                    no_resume=args.no_resume, tag=tag,
                )
            elif args.stage == "refine_local":
                _run_refine_local_for_backbone(
                    bk, tasks, roots, args.out_dir, worker_tmp, device,
                    block_mode=args.block_mode, batch_size=args.batch_size,
                    workers=args.workers, no_resume=args.no_resume, tag=tag,
                )
            elif args.stage == "dev27_final":
                _run_dev27_final_for_backbone(
                    bk, tasks, roots, args.out_dir, worker_tmp, device,
                    block_mode=args.block_mode, batch_size=args.batch_size,
                    workers=args.workers, no_resume=args.no_resume, tag=tag,
                )
            elif args.stage == "ad2_public":
                _run_ad2_public_for_backbone(
                    bk, tasks, roots, args.out_dir, worker_tmp, device,
                    block_mode=args.block_mode, batch_size=args.batch_size,
                    workers=args.workers, no_resume=args.no_resume, tag=tag,
                )
            elif args.stage == "ppca_pilot":
                _run_ppca_pilot_for_backbone(
                    bk, tasks, roots, args.out_dir, worker_tmp, device,
                    block_mode=args.block_mode, batch_size=args.batch_size,
                    workers=args.workers, no_resume=args.no_resume, tag=tag,
                )
            else:
                _run_res_sweep_for_backbone(
                    bk, tasks, roots, args.out_dir, worker_tmp, device,
                    block_mode=args.block_mode, batch_size=args.batch_size,
                    workers=args.workers, no_resume=args.no_resume, tag=tag,
                )
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"{tag} [ERROR] Backbone {bk} failed (isolated, continuing): {exc}\n{tb}", flush=True)
            errors[bk] = f"{type(exc).__name__}: {exc}"
            atomic_write_json(args.out_dir / "errors" / f"gpu{max(args.gpu_id, 0)}_{bk}.json", {bk: errors[bk]})

    # Write combined reports when running directly (not as a sub-worker of orchestrator)
    if args.gpu_id == -1:
        all_rows = _collect_checkpoint_rows(args.out_dir, args.stage)
        write_pilot_reports(args.out_dir, all_rows, stage=args.stage, wall_s=perf_counter() - t_wall, errors=errors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
