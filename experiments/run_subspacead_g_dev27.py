"""Compress SubspaceAD-G (DINOv2-G/14, single-scale 672 px, blocks 22-28) on MVTec AD + VisA (Dev-27).

Protocol parity with ``sota_lowmem_comparison.md`` (100% official train split, full-frame, 256x256):
  - Backbone: ``vit_giant_patch14_reg4_dinov2.lvd142m`` (FP16, truncated after block 28; 1,649.57 MB shared)
  - Features: mean of 0-based blocks (22, 23, 24, 25, 26, 27, 28) at single scale 672x672 (48x48 = 2,304 patches, D=1536)
  - PCA: exact single-pass float64 online covariance (Chan's parallel formula, < 20 MB RAM), tau = 0.99
  - Scoring: squared residual to normal subspace, upsample to 256x256, Gaussian blur (k=3, sigma=4.0), mtop 1% image score
  - Evaluation: AUPRO@5, AUPRO@30, Pixel AP, Pixel AUROC, Image AUROC + 10,000-resample paired image-cluster bootstrap

Memory-safe single-pass streaming design:
  - Train pass updates ``OnlineCovAccumulator`` batch-by-batch (no token caching in RAM).
  - Test pass streams batches through DINOv2-G and scores all 20 arms on the fly, keeping only (N_test, 256, 256)
    anomaly maps (< 2 GB RAM even on large classes; < 6 GB VRAM on a 15 GB GPU).
  - Atomic per-class JSON checkpoints with ``--resume`` enabled by default (fault-tolerant checkpoint resume).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gc
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any
import zlib

import numpy as np
import torch
from torch.nn import functional as F


def _ensure_repo_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


_ensure_repo_on_path()

from experiments.datasets.mvtec_visa import (  # noqa: E402
    EXPECTED_OFFICIAL_TRAIN_TOTALS,
    MVTEC_CATEGORIES,
    VISA_CATEGORIES,
    ClassSplit,
    ensure_official_dataset,
    find_mvtec_root,
    find_visa_root,
    load_mvtec_category,
    load_visa_category,
)
from lasq_ad.bank import encode_bank, load_bank  # noqa: E402
from lasq_ad.features import IMAGENET_MEAN, IMAGENET_STD, _iter_batches  # noqa: E402
from lasq_ad.metrics import (  # noqa: E402
    ExtendedLocalization,
    _fast_aupro_curve_per_image,
    _integrate_pro_batch,
    evaluate_predictions,
)
from lasq_ad.pca import PCASpectrum, select_basis  # noqa: E402
from lasq_ad.scoring import apply_blur, mtop1p_score  # noqa: E402
from lasq_ad.stats import holm_bonferroni_adjust, stratified_class_level_inference  # noqa: E402
from experiments.streaming_pca import OnlineCovAccumulator  # noqa: E402

GIANT_MODEL_NAME = "vit_giant_patch14_reg4_dinov2.lvd142m"
DEFAULT_IMG_SIZE = 672
DEFAULT_BLOCKS = (22, 23, 24, 25, 26, 27, 28)
DEFAULT_TAU = 0.99
DEFAULT_OUT_SIZE = (256, 256)
DEFAULT_BLUR_MODE = "gaussian_k3_s4"
DEFAULT_MTOP_FRAC = 0.01

# Recorded SubspaceAD-G reference values from data/sota_lowmem/sota_lowmem_per_class.csv for live parity checks.
SUBSPACEAD_G_REF: dict[str, dict[str, float]] = {
    "mvtec_ad/bottle": {"aupro5": 83.83, "aupro30": 97.03, "pixel_ap": 80.16, "image_auroc": 100.00, "k_top_ref": 843, "kib_ref": 5064.0},
    "mvtec_ad/cable": {"aupro5": 76.55, "aupro30": 93.14, "pixel_ap": 65.81, "image_auroc": 95.52, "k_top_ref": 1151, "kib_ref": 6912.0},
    "mvtec_ad/capsule": {"aupro5": 87.58, "aupro30": 97.56, "pixel_ap": 59.09, "image_auroc": 98.76, "k_top_ref": 817, "kib_ref": 4908.0},
    "mvtec_ad/carpet": {"aupro5": 88.43, "aupro30": 98.03, "pixel_ap": 53.77, "image_auroc": 99.72, "k_top_ref": 942, "kib_ref": 5658.0},
    "mvtec_ad/grid": {"aupro5": 90.24, "aupro30": 98.37, "pixel_ap": 58.36, "image_auroc": 100.00, "k_top_ref": 968, "kib_ref": 5814.0},
    "mvtec_ad/hazelnut": {"aupro5": 90.14, "aupro30": 98.29, "pixel_ap": 83.24, "image_auroc": 100.00, "k_top_ref": 1065, "kib_ref": 6396.0},
    "mvtec_ad/leather": {"aupro5": 91.50, "aupro30": 98.58, "pixel_ap": 42.33, "image_auroc": 100.00, "k_top_ref": 934, "kib_ref": 5610.0},
    "mvtec_ad/metal_nut": {"aupro5": 83.60, "aupro30": 97.03, "pixel_ap": 78.68, "image_auroc": 100.00, "k_top_ref": 1034, "kib_ref": 6210.0},
    "mvtec_ad/pill": {"aupro5": 92.28, "aupro30": 98.38, "pixel_ap": 59.69, "image_auroc": 98.72, "k_top_ref": 982, "kib_ref": 5898.0},
    "mvtec_ad/screw": {"aupro5": 90.58, "aupro30": 97.68, "pixel_ap": 58.27, "image_auroc": 97.40, "k_top_ref": 973, "kib_ref": 5844.0},
    "mvtec_ad/tile": {"aupro5": 68.21, "aupro30": 93.94, "pixel_ap": 66.47, "image_auroc": 100.00, "k_top_ref": 1059, "kib_ref": 6360.0},
    "mvtec_ad/toothbrush": {"aupro5": 87.97, "aupro30": 97.98, "pixel_ap": 60.14, "image_auroc": 100.00, "k_top_ref": 993, "kib_ref": 5964.0},
    "mvtec_ad/transistor": {"aupro5": 57.28, "aupro30": 74.99, "pixel_ap": 56.64, "image_auroc": 98.21, "k_top_ref": 1047, "kib_ref": 6288.0},
    "mvtec_ad/wood": {"aupro5": 84.75, "aupro30": 96.66, "pixel_ap": 70.85, "image_auroc": 99.56, "k_top_ref": 1123, "kib_ref": 6744.0},
    "mvtec_ad/zipper": {"aupro5": 83.96, "aupro30": 96.98, "pixel_ap": 65.39, "image_auroc": 99.95, "k_top_ref": 870, "kib_ref": 5226.0},
    "visa/candle": {"aupro5": 93.36, "aupro30": 98.78, "pixel_ap": 36.65, "image_auroc": 96.76, "k_top_ref": 858, "kib_ref": 5154.0},
    "visa/capsules": {"aupro5": 94.58, "aupro30": 98.71, "pixel_ap": 58.68, "image_auroc": 99.07, "k_top_ref": 981, "kib_ref": 5892.0},
    "visa/cashew": {"aupro5": 94.02, "aupro30": 98.96, "pixel_ap": 68.21, "image_auroc": 99.20, "k_top_ref": 987, "kib_ref": 5928.0},
    "visa/chewinggum": {"aupro5": 79.28, "aupro30": 96.09, "pixel_ap": 67.36, "image_auroc": 99.50, "k_top_ref": 988, "kib_ref": 5934.0},
    "visa/fryum": {"aupro5": 84.49, "aupro30": 96.38, "pixel_ap": 46.50, "image_auroc": 99.00, "k_top_ref": 962, "kib_ref": 5778.0},
    "visa/macaroni1": {"aupro5": 94.81, "aupro30": 98.91, "pixel_ap": 32.03, "image_auroc": 98.66, "k_top_ref": 896, "kib_ref": 5382.0},
    "visa/macaroni2": {"aupro5": 95.35, "aupro30": 99.06, "pixel_ap": 31.49, "image_auroc": 96.21, "k_top_ref": 957, "kib_ref": 5748.0},
    "visa/pcb1": {"aupro5": 88.54, "aupro30": 95.91, "pixel_ap": 73.63, "image_auroc": 97.83, "k_top_ref": 997, "kib_ref": 5988.0},
    "visa/pcb2": {"aupro5": 82.18, "aupro30": 94.07, "pixel_ap": 40.06, "image_auroc": 96.66, "k_top_ref": 1003, "kib_ref": 6024.0},
    "visa/pcb3": {"aupro5": 80.41, "aupro30": 95.37, "pixel_ap": 51.47, "image_auroc": 97.09, "k_top_ref": 973, "kib_ref": 5844.0},
    "visa/pcb4": {"aupro5": 66.54, "aupro30": 92.85, "pixel_ap": 37.04, "image_auroc": 99.08, "k_top_ref": 984, "kib_ref": 5910.0},
    "visa/pipe_fryum": {"aupro5": 92.66, "aupro30": 98.78, "pixel_ap": 53.69, "image_auroc": 99.50, "k_top_ref": 918, "kib_ref": 5514.0},
}

# Ordered arm registry (all 20 arms run in ONE single-pass DINOv2-G sweep).
ARM_SPECS: tuple[dict[str, Any], ...] = (
    # Uncompressed references
    {"arm": "SubspaceAD-G-FP32", "group": "reference", "kind": "fp32_ref", "method": "SubspaceAD-G-FP32", "budget": "full", "budget_kib": None},
    {"arm": "PCA-FP16_full", "group": "reference", "kind": "lasq_ad", "method": "PCA-FP16", "budget": "full", "budget_kib": None},
    {"arm": "Comp-FP16_full", "group": "reference", "kind": "lasq_ad", "method": "Comp-FP16", "budget": "full", "budget_kib": None},
    # Proposed Comp-LDCT-GPTQ4 rate-quality curve
    {"arm": "Comp-LDCT-GPTQ4_64k", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "64k", "budget_kib": 64.0},
    {"arm": "Comp-LDCT-GPTQ4_128k", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "128k", "budget_kib": 128.0},
    {"arm": "Comp-LDCT-GPTQ4_256k", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "256k", "budget_kib": 256.0},
    {"arm": "Comp-LDCT-GPTQ4_512k", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "512k", "budget_kib": 512.0},
    {"arm": "Comp-LDCT-GPTQ4_full", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "full", "budget_kib": None},
    # INT8 reference
    {"arm": "Comp-INT8_256k", "group": "int8_ref", "kind": "lasq_ad", "method": "Comp-INT8", "budget": "256k", "budget_kib": 256.0},
    {"arm": "Comp-INT8_full", "group": "int8_ref", "kind": "lasq_ad", "method": "Comp-INT8", "budget": "full", "budget_kib": None},
    # Ablation: RTN4 (without GPTQ)
    {"arm": "Comp-LDCT-RTN4_64k", "group": "ablation_rtn", "kind": "lasq_ad", "method": "Comp-LDCT-RTN4", "budget": "64k", "budget_kib": 64.0},
    {"arm": "Comp-LDCT-RTN4_128k", "group": "ablation_rtn", "kind": "lasq_ad", "method": "Comp-LDCT-RTN4", "budget": "128k", "budget_kib": 128.0},
    {"arm": "Comp-LDCT-RTN4_256k", "group": "ablation_rtn", "kind": "lasq_ad", "method": "Comp-LDCT-RTN4", "budget": "256k", "budget_kib": 256.0},
    {"arm": "Comp-LDCT-RTN4_full", "group": "ablation_rtn", "kind": "lasq_ad", "method": "Comp-LDCT-RTN4", "budget": "full", "budget_kib": None},
    # Ablation: PCA side (without complement duality)
    {"arm": "PCA-LDCT-GPTQ4_64k", "group": "ablation_pca", "kind": "lasq_ad", "method": "PCA-LDCT-GPTQ4", "budget": "64k", "budget_kib": 64.0},
    {"arm": "PCA-LDCT-GPTQ4_128k", "group": "ablation_pca", "kind": "lasq_ad", "method": "PCA-LDCT-GPTQ4", "budget": "128k", "budget_kib": 128.0},
    {"arm": "PCA-LDCT-GPTQ4_256k", "group": "ablation_pca", "kind": "lasq_ad", "method": "PCA-LDCT-GPTQ4", "budget": "256k", "budget_kib": 256.0},
    # Quantization ceiling oracle (exact same complement columns kept unquantized in FP32)
    {"arm": "Comp-Oracle-FP32_64k", "group": "oracle", "kind": "oracle", "method": "Comp-Oracle-FP32", "budget": "64k", "budget_kib": 64.0, "match_arm": "Comp-LDCT-GPTQ4_64k"},
    {"arm": "Comp-Oracle-FP32_128k", "group": "oracle", "kind": "oracle", "method": "Comp-Oracle-FP32", "budget": "128k", "budget_kib": 128.0, "match_arm": "Comp-LDCT-GPTQ4_128k"},
    {"arm": "Comp-Oracle-FP32_256k", "group": "oracle", "kind": "oracle", "method": "Comp-Oracle-FP32", "budget": "256k", "budget_kib": 256.0, "match_arm": "Comp-LDCT-GPTQ4_256k"},
)

HEADLINE_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("Comp-LDCT-GPTQ4_full_vs_FP32_ref", "Comp-LDCT-GPTQ4_full", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_512k_vs_FP32_ref", "Comp-LDCT-GPTQ4_512k", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_256k_vs_FP32_ref", "Comp-LDCT-GPTQ4_256k", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_128k_vs_FP32_ref", "Comp-LDCT-GPTQ4_128k", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_64k_vs_FP32_ref", "Comp-LDCT-GPTQ4_64k", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_full_vs_PCA-FP16", "Comp-LDCT-GPTQ4_full", "PCA-FP16_full"),
    ("Comp-LDCT-GPTQ4_256k_vs_PCA-LDCT-GPTQ4_256k", "Comp-LDCT-GPTQ4_256k", "PCA-LDCT-GPTQ4_256k"),
    ("Comp-LDCT-GPTQ4_128k_vs_PCA-LDCT-GPTQ4_128k", "Comp-LDCT-GPTQ4_128k", "PCA-LDCT-GPTQ4_128k"),
    ("Comp-LDCT-GPTQ4_64k_vs_PCA-LDCT-GPTQ4_64k", "Comp-LDCT-GPTQ4_64k", "PCA-LDCT-GPTQ4_64k"),
    ("Comp-LDCT-GPTQ4_256k_vs_RTN4_256k", "Comp-LDCT-GPTQ4_256k", "Comp-LDCT-RTN4_256k"),
    ("Comp-LDCT-GPTQ4_128k_vs_RTN4_128k", "Comp-LDCT-GPTQ4_128k", "Comp-LDCT-RTN4_128k"),
    ("Comp-LDCT-GPTQ4_64k_vs_RTN4_64k", "Comp-LDCT-GPTQ4_64k", "Comp-LDCT-RTN4_64k"),
    ("Comp-LDCT-GPTQ4_256k_vs_Oracle_256k", "Comp-LDCT-GPTQ4_256k", "Comp-Oracle-FP32_256k"),
    ("Comp-LDCT-GPTQ4_128k_vs_Oracle_128k", "Comp-LDCT-GPTQ4_128k", "Comp-Oracle-FP32_128k"),
    ("Comp-LDCT-GPTQ4_64k_vs_Oracle_64k", "Comp-LDCT-GPTQ4_64k", "Comp-Oracle-FP32_64k"),
)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2))


def load_dinov2_giant_encoder(
    device: torch.device,
    *,
    blocks: tuple[int, ...] = DEFAULT_BLOCKS,
    model_name: str = GIANT_MODEL_NAME,
) -> tuple[torch.nn.Module, int]:
    """Load frozen DINOv2-G/14-reg4 truncated after ``max(blocks)``, returning ``(model, shared_bytes)``."""
    import timm

    max_block = max(blocks)
    model = timm.create_model(model_name, pretrained=True, dynamic_img_size=True)
    model.blocks = model.blocks[: max_block + 1]
    model = model.eval().requires_grad_(False)
    if device.type == "cuda":
        model = model.half()
    model = model.to(device)
    shared_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return model, int(shared_bytes)


@torch.no_grad()
def forward_dinov2_giant_batch(
    batch: torch.Tensor,
    encoder: torch.nn.Module,
    device: torch.device,
    blocks: tuple[int, ...] = DEFAULT_BLOCKS,
) -> torch.Tensor:
    """Extract mean patch tokens ``(B, N_patches, D)`` in float32 on ``device``."""
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    x = batch.to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))
    levels = encoder.forward_intermediates(
        x,
        indices=list(blocks),
        norm=False,
        stop_early=True,
        output_fmt="NLC",
        intermediates_only=True,
        return_prefix_tokens=True,
    )
    acc = levels[0][0].float()
    for t in levels[1:]:
        acc = acc + t[0].float()
    return acc / float(len(levels))


def build_all_arms(
    spectrum: PCASpectrum,
    cov_f64: torch.Tensor,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Build and load all 20 arms onto ``device`` from a single ``(PCASpectrum, cov_f64)``."""
    built: dict[str, dict[str, Any]] = {}
    dim = int(spectrum.dim)
    cov_trace = float(torch.trace(cov_f64).item())

    for spec in ARM_SPECS:
        arm = spec["arm"]
        kind = spec["kind"]
        t0 = perf_counter()

        if kind == "fp32_ref":
            chosen_side, u_top, full_m = select_basis(spectrum, "top")
            raw_bytes = int((u_top.shape[1] + 1) * dim * 4)
            head = {
                "mu": spectrum.mu.to(device=device, dtype=torch.float32),
                "Q": u_top.to(device=device, dtype=torch.float32),
                "side": chosen_side,
                "dim": dim,
                "m": int(u_top.shape[1]),
                "codec": "fp32",
            }
            built[arm] = {
                "spec": spec,
                "head": head,
                "raw_bytes": raw_bytes,
                "raw_kib": raw_bytes / 1024.0,
                "zip_kib": raw_bytes / 1024.0,
                "m_cols": int(u_top.shape[1]),
                "full_m": int(full_m),
                "k_top": int(spectrum.k_top),
                "side": chosen_side,
                "encode_ms": (perf_counter() - t0) * 1000.0,
                "load_ms": 0.0,
                "qr_ms": 0.0,
                "q_vram_kib": (head["Q"].numel() * 4 + head["mu"].numel() * 4) / 1024.0,
                "sin_theta_max": 0.0,
                "orthonorm_fro_err": 0.0,
                "build_energy_ratio": 0.0,
            }
        elif kind == "lasq_ad":
            method = spec["method"]
            budget_kib = spec["budget_kib"]
            side_override = "minor" if method.startswith("Comp-") else ("top" if method.startswith("PCA-") else None)
            enc = encode_bank(
                [spectrum],
                method,
                budget_kib=budget_kib,
                covs=[cov_f64],
                use_qr=True,
                side_mode=side_override,
                scale_weights=(1.0,),
            )
            encode_ms = (perf_counter() - t0) * 1000.0
            payload = enc["payload"]
            loaded = load_bank(
                payload,
                device=device,
                true_bases=enc["true_bases"],
                compute_diagnostics=True,
            )
            head = loaded["heads"][0]
            diag = loaded["diagnostics"][0]
            zip_kib = len(zlib.compress(payload, level=9)) / 1024.0
            # Post-QR build energy leakage (only defined cleanly on complement side)
            leak = 0.0
            if head["side"] == "minor" and head["m"] > 0 and cov_trace > 0.0:
                q64 = head["Q"].detach().cpu().to(torch.float64)
                leak = float(torch.trace(q64.T @ cov_f64 @ q64).item() / cov_trace)

            built[arm] = {
                "spec": spec,
                "head": head,
                "raw_bytes": int(enc["raw_bytes"]),
                "raw_kib": float(enc["raw_bytes"]) / 1024.0,
                "zip_kib": float(zip_kib),
                "m_cols": int(head["m"]),
                "full_m": int(diag["full_m"]),
                "k_top": int(spectrum.k_top),
                "side": str(head["side"]),
                "encode_ms": float(encode_ms),
                "load_ms": float(loaded["load_ms"]),
                "qr_ms": float(loaded["load_breakdown_ms"]["qr_ms"]),
                "q_vram_kib": float(loaded["q_vram_bytes"]) / 1024.0,
                "sin_theta_max": float(diag["sin_theta_max"]) if diag["sin_theta_max"] is not None else 0.0,
                "orthonorm_fro_err": float(diag["orthonorm_fro_err"]),
                "build_energy_ratio": float(leak),
            }
        elif kind == "oracle":
            matched = built[spec["match_arm"]]
            m_keep = int(matched["m_cols"])
            chosen_side, u_minor, full_m = select_basis(spectrum, "minor", max_cols=m_keep)
            raw_bytes = int((u_minor.shape[1] + 1) * dim * 4)
            head = {
                "mu": spectrum.mu.to(device=device, dtype=torch.float32),
                "Q": u_minor.to(device=device, dtype=torch.float32),
                "side": chosen_side,
                "dim": dim,
                "m": int(u_minor.shape[1]),
                "codec": "fp32_oracle",
            }
            built[arm] = {
                "spec": spec,
                "head": head,
                "raw_bytes": raw_bytes,
                "raw_kib": raw_bytes / 1024.0,
                "zip_kib": raw_bytes / 1024.0,
                "m_cols": int(u_minor.shape[1]),
                "full_m": int(full_m),
                "k_top": int(spectrum.k_top),
                "side": chosen_side,
                "encode_ms": (perf_counter() - t0) * 1000.0,
                "load_ms": 0.0,
                "qr_ms": 0.0,
                "q_vram_kib": (head["Q"].numel() * 4 + head["mu"].numel() * 4) / 1024.0,
                "sin_theta_max": 0.0,
                "orthonorm_fro_err": 0.0,
                "build_energy_ratio": 0.0,
            }
        else:
            raise ValueError(f"Unknown arm kind: {kind}")

    return built


@torch.no_grad()
def score_token_batch_single_head(
    tokens: torch.Tensor,
    head: dict[str, Any],
    *,
    out_size: tuple[int, int] = DEFAULT_OUT_SIZE,
    blur_mode: str = DEFAULT_BLUR_MODE,
    mtop_frac: float = DEFAULT_MTOP_FRAC,
) -> tuple[np.ndarray, np.ndarray]:
    """Score one batch ``(B, N_patches, D)`` on GPU/CPU and return ``(img_scores_fp32, maps_fp32_256)``."""
    bsz, n_patches, dim = tokens.shape
    side_p = int(round(math.sqrt(n_patches)))
    if side_p * side_p != n_patches:
        raise ValueError(f"Non-square patch grid: {n_patches}")

    x = tokens.reshape(-1, dim)
    z = x - head["mu"]
    q_mat = head["Q"]
    m = int(head["m"])
    side = head["side"]

    if side == "top":
        if m == 0:
            err = z.square().sum(dim=-1)
        else:
            proj = z @ q_mat
            resid = z - (proj @ q_mat.T)
            err = resid.square().sum(dim=-1)
    elif side == "minor":
        if m == 0:
            err = torch.zeros(z.shape[0], device=z.device, dtype=torch.float32)
        else:
            proj = z @ q_mat
            err = proj.square().sum(dim=-1)
    else:
        raise ValueError(f"Unknown side: {side}")

    grid = err.reshape(bsz, 1, side_p, side_p)
    up = F.interpolate(grid, size=out_size, mode="bilinear", align_corners=False)
    blurred = apply_blur(up, blur_mode).squeeze(1)
    img_scores = mtop1p_score(blurred, frac=mtop_frac)
    return img_scores.cpu().numpy().astype(np.float32), blurred.cpu().numpy().astype(np.float32)


def evaluate_class_arms(
    dataset: str,
    category: str,
    labels: np.ndarray,
    masks: np.ndarray,
    built_arms: dict[str, dict[str, Any]],
    scores_by_arm: dict[str, np.ndarray],
    maps_by_arm: dict[str, np.ndarray],
    device: torch.device,
    *,
    train_s: float,
    test_s: float,
    n_train: int,
    n_test: int,
    dim: int,
    img_size: int,
    blocks: tuple[int, ...],
    shared_bytes: int,
    n_bootstrap: int = 10000,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute exact metrics + paired image-cluster bootstrap AUPRO@5 draws for all 20 arms."""
    ev = ExtendedLocalization(masks).on_device(device)
    fp32_kib = float(built_arms["SubspaceAD-G-FP32"]["raw_kib"])
    rows: dict[str, dict[str, Any]] = {}

    # Shared deterministic image-cluster bootstrap weights across all arms of this class
    cat_seed = (2026 + zlib.crc32(f"{dataset}/{category}".encode("utf-8"))) & 0xFFFFFFFF
    rng = np.random.default_rng(cat_seed)
    n_imgs = int(masks.shape[0])
    idx = rng.integers(0, n_imgs, size=(n_bootstrap, n_imgs))
    sample_weights = np.zeros((n_bootstrap, n_imgs), dtype=np.float64)
    for b_i in range(n_bootstrap):
        sample_weights[b_i] = np.bincount(idx[b_i], minlength=n_imgs)

    boot_draws: dict[str, np.ndarray] = {}

    for spec in ARM_SPECS:
        arm = spec["arm"]
        info = built_arms[arm]
        img_scores = scores_by_arm[arm]
        pred_maps = maps_by_arm[arm]

        metrics = evaluate_predictions(labels, masks, img_scores, pred_maps, device, evaluator=ev)
        bg_c, bg_t, reg_ov, reg_c = _fast_aupro_curve_per_image(masks, pred_maps, fpr_cap=0.05, n_bins=512)
        boot_aupro5 = _integrate_pro_batch(bg_c, bg_t, reg_ov, reg_c, sample_weights, fpr_cap=0.05) * 100.0
        boot_draws[arm] = boot_aupro5.astype(np.float32)

        small_v = metrics.get("small_aupro_05")
        rows[arm] = {
            "dataset": dataset,
            "category": category,
            "arm": arm,
            "group": spec["group"],
            "method": spec["method"],
            "budget": spec["budget"],
            "dim": int(dim),
            "img_size": int(img_size),
            "blocks": ",".join(str(b) for b in blocks),
            "shared_mib": round(shared_bytes / (1024.0 * 1024.0), 3),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "k_top": int(info["k_top"]),
            "m_cols": int(info["m_cols"]),
            "full_m": int(info["full_m"]),
            "side": info["side"],
            "raw_bytes": int(info["raw_bytes"]),
            "raw_kib": round(float(info["raw_kib"]), 3),
            "zip_kib": round(float(info["zip_kib"]), 3),
            "compression_vs_fp32": round(fp32_kib / max(float(info["raw_kib"]), 1e-6), 2),
            "aupro5": round(float(metrics["aupro_05"]) * 100.0, 4),
            "aupro30": round(float(metrics["aupro_30"]) * 100.0, 4),
            "small_aupro5": round(float(small_v) * 100.0, 4) if small_v is not None else "",
            "pixel_ap": round(float(metrics["pixel_ap"]) * 100.0, 4),
            "pixel_auroc": round(float(metrics["pixel_auroc"]) * 100.0, 4),
            "image_auroc": round(float(metrics["image_auroc"]) * 100.0, 4),
            "sin_theta_max": round(float(info["sin_theta_max"]), 6),
            "orthonorm_fro_err": round(float(info["orthonorm_fro_err"]), 8),
            "build_energy_ratio": round(float(info["build_energy_ratio"]), 6),
            "encode_ms": round(float(info["encode_ms"]), 3),
            "load_ms": round(float(info["load_ms"]), 3),
            "qr_ms": round(float(info["qr_ms"]), 3),
            "q_vram_kib": round(float(info["q_vram_kib"]), 3),
        }

    ckpt = {
        "dataset": dataset,
        "category": category,
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_bootstrap": int(n_bootstrap),
        "train_s": round(float(train_s), 2),
        "test_s": round(float(test_s), 2),
        "rows": rows,
    }
    return ckpt, boot_draws


def run_single_class_real(
    split: ClassSplit,
    encoder: torch.nn.Module,
    shared_bytes: int,
    device: torch.device,
    *,
    img_size: int = DEFAULT_IMG_SIZE,
    blocks: tuple[int, ...] = DEFAULT_BLOCKS,
    tau: float = DEFAULT_TAU,
    batch_size: int = 4,
    workers: int = 4,
    out_size: tuple[int, int] = DEFAULT_OUT_SIZE,
    blur_mode: str = DEFAULT_BLUR_MODE,
    mtop_frac: float = DEFAULT_MTOP_FRAC,
    n_bootstrap: int = 10000,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run train streaming PCA + single-pass streaming test evaluation for one real class."""
    dim = int(getattr(encoder, "embed_dim", 1536))
    acc = OnlineCovAccumulator(dim=dim, device=device)

    t_tr0 = perf_counter()
    for (batch_img,) in _iter_batches(
        split.train_paths,
        "full-frame",
        batch_size,
        sizes=(img_size,),
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        workers=workers,
    ):
        toks = forward_dinov2_giant_batch(batch_img, encoder, device, blocks=blocks)
        acc.update(toks)
        del toks
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_s = perf_counter() - t_tr0

    spectrum, cov_f64 = acc.finalize(ev_threshold=tau)
    del acc
    built_arms = build_all_arms(spectrum, cov_f64, device)

    scores_chunks: dict[str, list[np.ndarray]] = {s["arm"]: [] for s in ARM_SPECS}
    maps_chunks: dict[str, list[np.ndarray]] = {s["arm"]: [] for s in ARM_SPECS}

    t_te0 = perf_counter()
    for (batch_img,) in _iter_batches(
        split.test_paths,
        "full-frame",
        batch_size,
        sizes=(img_size,),
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        workers=workers,
    ):
        toks = forward_dinov2_giant_batch(batch_img, encoder, device, blocks=blocks)
        for spec in ARM_SPECS:
            arm = spec["arm"]
            sc, mp = score_token_batch_single_head(
                toks,
                built_arms[arm]["head"],
                out_size=out_size,
                blur_mode=blur_mode,
                mtop_frac=mtop_frac,
            )
            scores_chunks[arm].append(sc)
            maps_chunks[arm].append(mp)
        del toks
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_s = perf_counter() - t_te0

    scores_by_arm = {arm: np.concatenate(ch, axis=0) for arm, ch in scores_chunks.items()}
    maps_by_arm = {arm: np.concatenate(ch, axis=0) for arm, ch in maps_chunks.items()}

    ckpt, boot_draws = evaluate_class_arms(
        split.dataset,
        split.category,
        split.labels,
        split.masks,
        built_arms,
        scores_by_arm,
        maps_by_arm,
        device,
        train_s=train_s,
        test_s=test_s,
        n_train=len(split.train_paths),
        n_test=len(split.test_paths),
        dim=dim,
        img_size=img_size,
        blocks=blocks,
        shared_bytes=shared_bytes,
        n_bootstrap=n_bootstrap,
    )

    del built_arms, scores_chunks, maps_chunks, scores_by_arm, maps_by_arm, spectrum, cov_f64
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt, boot_draws


def run_paired_image_bootstrap_over_checkpoints(
    ckpt_dir: Path,
    checkpoints: list[dict[str, Any]],
    arm_a: str,
    arm_b: str,
    *,
    seed: int = 2026,
    equiv_margin_pp: float = 0.50,
) -> dict[str, Any]:
    """Stratified equal-dataset macro paired image-cluster bootstrap on AUPRO@5 (pp)."""
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ck in checkpoints:
        if arm_a in ck["rows"] and arm_b in ck["rows"]:
            by_ds[ck["dataset"]].append(ck)

    if not by_ds:
        return {"contrast": f"{arm_a}_vs_{arm_b}", "n_classes": 0}

    ds_boot_diffs: list[np.ndarray] = []
    ds_obs_diffs: list[float] = []
    deltas_by_stratum: dict[str, dict[str, float]] = {}

    min_len: int | None = None
    loaded_boot: dict[tuple[str, str], np.ndarray] = {}
    for ds_name, cks in by_ds.items():
        for ck in cks:
            npz_path = ckpt_dir / f"{ck['dataset']}__{ck['category']}_boot.npz"
            if npz_path.is_file():
                with np.load(npz_path) as data:
                    if arm_a in data and arm_b in data:
                        diff_b = data[arm_a].astype(np.float64) - data[arm_b].astype(np.float64)
                        loaded_boot[(ck["dataset"], ck["category"])] = diff_b
                        min_len = len(diff_b) if min_len is None else min(min_len, len(diff_b))

    for ds_name in sorted(by_ds.keys()):
        cks = by_ds[ds_name]
        obs_list = []
        boot_list = []
        deltas_by_stratum[ds_name] = {}
        for ck in cks:
            diff_obs = float(ck["rows"][arm_a]["aupro5"]) - float(ck["rows"][arm_b]["aupro5"])
            obs_list.append(diff_obs)
            deltas_by_stratum[ds_name][ck["category"]] = diff_obs
            key = (ck["dataset"], ck["category"])
            if key in loaded_boot and min_len is not None:
                boot_list.append(loaded_boot[key][:min_len])
        ds_obs_diffs.append(float(np.mean(obs_list)))
        if len(boot_list) == len(cks):
            ds_boot_diffs.append(np.nanmean(np.stack(boot_list, axis=0), axis=0))

    macro_obs = float(np.mean(ds_obs_diffs))
    if len(ds_boot_diffs) == len(by_ds):
        macro_boot = np.nanmean(np.stack(ds_boot_diffs, axis=0), axis=0)
        valid = macro_boot[np.isfinite(macro_boot)]
        ci_lo, ci_hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (macro_obs, macro_obs)
    else:
        ci_lo, ci_hi = macro_obs, macro_obs

    if ci_lo > 0.0:
        verdict = "WIN"
    elif ci_hi < 0.0:
        verdict = "LOSS"
    elif ci_lo >= -equiv_margin_pp and ci_hi <= equiv_margin_pp:
        verdict = "EQUIV"
    else:
        verdict = "INCONC"

    cls_stats = stratified_class_level_inference(
        deltas_by_stratum,
        n_resamples=2000,
        tie_margin_pp=equiv_margin_pp,
        seed=seed,
    )
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_classes": int(cls_stats["n_classes_total"]),
        "diff_pp": round(macro_obs, 4),
        "boot_ci95_lo": round(float(ci_lo), 4),
        "boot_ci95_hi": round(float(ci_hi), 4),
        "verdict": verdict,
        "wins": int(cls_stats["wins_gt_margin"]),
        "ties": int(cls_stats["ties_within_margin"]),
        "losses": int(cls_stats["losses_lt_neg_margin"]),
        "class_bca_lo": round(float(cls_stats["bca_ci95_low_pp"]), 4),
        "class_bca_hi": round(float(cls_stats["bca_ci95_high_pp"]), 4),
        "p_signflip": round(float(cls_stats["signflip_p_two_sided"]), 6),
    }


def rebuild_reports(
    out_dir: Path,
    *,
    n_bootstrap: int = 10000,
    run_meta: dict[str, Any] | None = None,
) -> None:
    """Aggregate all completed per-class checkpoints into CSV + Markdown + bootstrap tables."""
    ckpt_dir = out_dir / "checkpoints"
    ckpts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ckpt_dir.glob("*.json"))]
    if not ckpts:
        return

    # 1) Per-class CSV
    all_rows: list[dict[str, Any]] = []
    for ck in ckpts:
        for spec in ARM_SPECS:
            if spec["arm"] in ck["rows"]:
                all_rows.append(ck["rows"][spec["arm"]])

    fieldnames = list(all_rows[0].keys())
    csv_lines = [",".join(fieldnames)]
    for r in all_rows:
        csv_lines.append(",".join(str(r[k]) for k in fieldnames))
    atomic_write_text(out_dir / "subspacead_g_compression_per_class.csv", "\n".join(csv_lines) + "\n")

    # 2) Summary by arm (MVTec AD, VisA, Dev-27 equal-dataset macro)
    by_arm_ds: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    datasets_present = sorted({ck["dataset"] for ck in ckpts})
    for r in all_rows:
        by_arm_ds[(r["arm"], r["dataset"])].append(r)

    summary_rows: list[dict[str, Any]] = []
    fp32_macro_aupro5 = None
    for spec in ARM_SPECS:
        arm = spec["arm"]
        ds_means: dict[str, dict[str, float]] = {}
        for ds in datasets_present:
            rs = by_arm_ds.get((arm, ds), [])
            if not rs:
                continue
            ds_means[ds] = {
                "n": len(rs),
                "raw_kib": float(np.mean([x["raw_kib"] for x in rs])),
                "zip_kib": float(np.mean([x["zip_kib"] for x in rs])),
                "compression": float(np.mean([x["compression_vs_fp32"] for x in rs])),
                "m_cols": float(np.mean([x["m_cols"] for x in rs])),
                "aupro5": float(np.mean([x["aupro5"] for x in rs])),
                "aupro30": float(np.mean([x["aupro30"] for x in rs])),
                "pixel_ap": float(np.mean([x["pixel_ap"] for x in rs])),
                "pixel_auroc": float(np.mean([x["pixel_auroc"] for x in rs])),
                "image_auroc": float(np.mean([x["image_auroc"] for x in rs])),
                "load_ms": float(np.mean([x["load_ms"] for x in rs])),
            }
        if not ds_means:
            continue
        macro = {
            k: float(np.mean([m[k] for m in ds_means.values()]))
            for k in ("raw_kib", "zip_kib", "compression", "m_cols", "aupro5", "aupro30", "pixel_ap", "pixel_auroc", "image_auroc", "load_ms")
        }
        if arm == "SubspaceAD-G-FP32":
            fp32_macro_aupro5 = macro["aupro5"]
        delta_fp32 = 0.0 if fp32_macro_aupro5 is None else macro["aupro5"] - fp32_macro_aupro5

        row: dict[str, Any] = {
            "arm": arm,
            "group": spec["group"],
            "budget": spec["budget"],
            "n_mvtec": int(ds_means.get("mvtec_ad", {}).get("n", 0)),
            "n_visa": int(ds_means.get("visa", {}).get("n", 0)),
            "raw_kib": round(macro["raw_kib"], 2),
            "zip_kib": round(macro["zip_kib"], 2),
            "compression_vs_fp32": round(macro["compression"], 2),
            "m_cols": round(macro["m_cols"], 1),
            "mvtec_aupro5": round(ds_means["mvtec_ad"]["aupro5"], 2) if "mvtec_ad" in ds_means else "",
            "visa_aupro5": round(ds_means["visa"]["aupro5"], 2) if "visa" in ds_means else "",
            "macro_aupro5": round(macro["aupro5"], 2),
            "delta_vs_fp32_pp": round(delta_fp32, 2),
            "macro_aupro30": round(macro["aupro30"], 2),
            "macro_pixel_ap": round(macro["pixel_ap"], 2),
            "macro_image_auroc": round(macro["image_auroc"], 2),
            "load_ms": round(macro["load_ms"], 2),
        }
        summary_rows.append(row)

    if summary_rows:
        s_fields = list(summary_rows[0].keys())
        s_lines = [",".join(s_fields)]
        for r in summary_rows:
            s_lines.append(",".join(str(r[k]) for k in s_fields))
        atomic_write_text(out_dir / "subspacead_g_compression_summary.csv", "\n".join(s_lines) + "\n")

        md = [
            "# Compressing SubspaceAD-G (DINOv2-G/14, 672 px, blocks 22–28) on MVTec AD + VisA",
            "",
            f"Completed classes: MVTec AD = {summary_rows[0]['n_mvtec']}/15, VisA = {summary_rows[0]['n_visa']}/12.",
            "",
            "| Arm | Budget | Raw KiB | Comp. vs FP32 | Cols | MVTec AUPRO@5 | VisA AUPRO@5 | Macro AUPRO@5 | Δ vs FP32 (pp) | Pixel AP | I-AUROC | Load ms |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in summary_rows:
            md.append(
                f"| `{r['arm']}` | {r['budget']} | {r['raw_kib']:.1f} | {r['compression_vs_fp32']:.1f}× | {r['m_cols']:.0f} | "
                f"{r['mvtec_aupro5']} | {r['visa_aupro5']} | **{r['macro_aupro5']:.2f}** | {r['delta_vs_fp32_pp']:+.2f} | "
                f"{r['macro_pixel_ap']:.2f} | {r['macro_image_auroc']:.2f} | {r['load_ms']:.2f} |"
            )
        atomic_write_text(out_dir / "subspacead_g_compression_summary.md", "\n".join(md) + "\n")

    # 3) Paired image-cluster bootstrap contrasts
    contrast_rows: list[dict[str, Any]] = []
    for name, a, b in HEADLINE_CONTRASTS:
        res = run_paired_image_bootstrap_over_checkpoints(ckpt_dir, ckpts, a, b)
        if res.get("n_classes", 0) > 0:
            res["contrast"] = name
            contrast_rows.append(res)
    if contrast_rows:
        p_adj = holm_bonferroni_adjust({r["contrast"]: r["p_signflip"] for r in contrast_rows})
        for r in contrast_rows:
            r["p_holm"] = round(float(p_adj[r["contrast"]]), 6)

        c_fields = ["contrast", "arm_a", "arm_b", "n_classes", "diff_pp", "boot_ci95_lo", "boot_ci95_hi", "verdict", "wins", "ties", "losses", "class_bca_lo", "class_bca_hi", "p_signflip", "p_holm"]
        c_lines = [",".join(c_fields)]
        for r in contrast_rows:
            c_lines.append(",".join(str(r[k]) for k in c_fields))
        atomic_write_text(out_dir / "subspacead_g_compression_contrasts.csv", "\n".join(c_lines) + "\n")

        cmd = [
            "# SubspaceAD-G Compression — Paired Image-Cluster Bootstrap Contrasts (AUPRO@5)",
            "",
            "| Contrast | Δ (pp) | 95% Boot CI | Verdict (±0.50 pp) | W/T/L | p (Holm) |",
            "| :--- | ---: | :---: | :---: | :---: | ---: |",
        ]
        for r in contrast_rows:
            cmd.append(
                f"| `{r['contrast']}` | {r['diff_pp']:+.2f} | [{r['boot_ci95_lo']:+.2f}, {r['boot_ci95_hi']:+.2f}] | "
                f"**{r['verdict']}** | {r['wins']}/{r['ties']}/{r['losses']} | {r['p_holm']:.4f} |"
            )
        atomic_write_text(out_dir / "subspacead_g_compression_contrasts.md", "\n".join(cmd) + "\n")

    if run_meta is not None:
        meta = dict(run_meta)
        meta["completed_classes"] = sorted(f"{ck['dataset']}/{ck['category']}" for ck in ckpts)
        atomic_write_json(out_dir / "run_metadata.json", meta)


def run_synthetic_smoke_test(out_dir: Path) -> int:
    """Fast CPU-only end-to-end verification using synthetic D=128 patch tokens (all 20 arms + bootstrap)."""
    print("[SMOKE TEST] Running synthetic CPU verification of all 20 arms + streaming scorer + bootstrap ...", flush=True)
    device = torch.device("cpu")
    rng = np.random.default_rng(42)
    torch.manual_seed(42)

    dim = 128
    side_p = 8  # 64 patches/image
    n_train, n_test = 10, 12

    # Build a synthetic low-rank + complement subspace structure (k_top ~ 80/128)
    basis_full, _ = torch.linalg.qr(torch.randn(dim, dim))
    s_vals = torch.cat([torch.linspace(3.0, 0.3, 80), torch.linspace(0.05, 0.01, dim - 80)])

    for ds, cat in (("mvtec_ad", "bottle"), ("visa", "candle")):
        acc = OnlineCovAccumulator(dim=dim, device=device)
        for _ in range(n_train):
            z = torch.randn(1, side_p * side_p, dim) * s_vals
            toks = z @ basis_full.T
            acc.update(toks)
        spectrum, cov_f64 = acc.finalize(ev_threshold=0.99)
        built = build_all_arms(spectrum, cov_f64, device)

        labels = np.array([0] * 4 + [1] * (n_test - 4), dtype=np.int64)
        masks = np.zeros((n_test, 32, 32), dtype=bool)
        scores_by_arm: dict[str, list[np.ndarray]] = {s["arm"]: [] for s in ARM_SPECS}
        maps_by_arm: dict[str, list[np.ndarray]] = {s["arm"]: [] for s in ARM_SPECS}

        for i in range(n_test):
            z = torch.randn(1, side_p * side_p, dim) * s_vals
            if labels[i] == 1:
                # Inject defect energy into complement directions on patch (3, 4)
                z[0, 3 * side_p + 4, 90:] += 4.0
                masks[i, 12:16, 16:20] = True
            toks = z @ basis_full.T
            for spec in ARM_SPECS:
                arm = spec["arm"]
                sc, mp = score_token_batch_single_head(toks, built[arm]["head"], out_size=(32, 32))
                scores_by_arm[arm].append(sc)
                maps_by_arm[arm].append(mp)

        ck, boot_draws = evaluate_class_arms(
            ds, cat, labels, masks, built,
            {k: np.concatenate(v, axis=0) for k, v in scores_by_arm.items()},
            {k: np.concatenate(v, axis=0) for k, v in maps_by_arm.items()},
            device,
            train_s=0.1, test_s=0.1, n_train=n_train, n_test=n_test,
            dim=dim, img_size=112, blocks=DEFAULT_BLOCKS, shared_bytes=1649567744,
            n_bootstrap=200,
        )
        (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "checkpoints" / f"{ds}__{cat}_boot.npz", **boot_draws)
        atomic_write_json(out_dir / "checkpoints" / f"{ds}__{cat}.json", ck)
        fp32_p = ck["rows"]["SubspaceAD-G-FP32"]["aupro5"]
        full_p = ck["rows"]["Comp-LDCT-GPTQ4_full"]["aupro5"]
        print(f"  [{ds}/{cat}] FP32={fp32_p:.2f} | Comp-LDCT-GPTQ4_full={full_p:.2f} | k_top={spectrum.k_top}/{dim}", flush=True)
        assert abs(fp32_p - full_p) < 5.0, f"Unexpected divergence in smoke test: {fp32_p} vs {full_p}"

    rebuild_reports(out_dir, n_bootstrap=200, run_meta={"mode": "smoke_test"})
    assert (out_dir / "subspacead_g_compression_summary.md").is_file()
    assert (out_dir / "subspacead_g_compression_contrasts.md").is_file()
    print("[SMOKE TEST] PASSED! Outputs written to", out_dir, flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compress SubspaceAD-G (DINOv2-G/14) on MVTec AD + VisA.")
    p.add_argument("--datasets", default="mvtec_ad,visa", help="Comma-separated: mvtec_ad,visa")
    p.add_argument("--categories", default="", help="Optional comma-separated subset of categories (e.g. bottle)")
    p.add_argument("--data-root", default="./datasets", help="Directory for official datasets")
    p.add_argument("--mvtec-root", default="", help="Explicit MVTec AD root (auto-downloaded if empty)")
    p.add_argument("--visa-root", default="", help="Explicit VisA root (auto-downloaded if empty)")
    p.add_argument("--out-dir", default="./outputs/subspacead_g_dev27", help="Output directory")
    p.add_argument("--repo-dir", "--sc203-repo", dest="repo_dir", default="", help="Optional path to lasq-ad repo")
    p.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Single-scale input resolution (default: 672)")
    p.add_argument("--blocks", default=",".join(str(b) for b in DEFAULT_BLOCKS), help="Comma-separated 0-based blocks")
    p.add_argument("--tau", type=float, default=DEFAULT_TAU, help="PCA explained variance threshold (default: 0.99)")
    p.add_argument("--blur-mode", default=DEFAULT_BLUR_MODE, help="Blur mode (default: gaussian_k3_s4)")
    p.add_argument("--mtop-frac", type=float, default=DEFAULT_MTOP_FRAC, help="Top pixel fraction for image score")
    p.add_argument("--batch-size", type=int, default=0, help="Batch size (0 = auto: 4 on T4/<=16GB, 8 on L4/A100)")
    p.add_argument("--workers", type=int, default=4, help="Image loader threads")
    p.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples (default: 10000)")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and re-run")
    p.add_argument("--smoke-test", action="store_true", help="Run fast CPU synthetic verification")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.repo_dir:
        repo_path = str(Path(args.repo_dir).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        return run_synthetic_smoke_test(out_dir)

    blocks = tuple(int(x.strip()) for x in args.blocks.split(",") if x.strip())
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    cat_filter = {c.strip() for c in args.categories.split(",") if c.strip()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    if args.batch_size > 0:
        batch_size = int(args.batch_size)
    else:
        batch_size = 8 if vram_gb >= 20.0 else 4

    print(f"Device: {gpu_name} ({vram_gb:.1f} GB VRAM) | batch_size={batch_size} | img_size={args.img_size} | blocks={blocks}", flush=True)

    # Resolve or auto-download official datasets
    data_root = Path(args.data_root)
    ds_roots: dict[str, Path] = {}
    for ds in datasets:
        explicit = args.mvtec_root if ds == "mvtec_ad" else args.visa_root
        if explicit:
            ds_roots[ds] = Path(explicit)
        else:
            finder = find_mvtec_root if ds == "mvtec_ad" else find_visa_root
            found = finder([data_root, Path("/content"), Path("/tmp/sc203_datasets")])
            if found is not None:
                ds_roots[ds] = found
            else:
                ds_roots[ds] = ensure_official_dataset(ds, dest_root=data_root, search_existing=(Path("/content"),))

    # Load frozen DINOv2-G/14 truncated after max(blocks)
    print(f"Loading {GIANT_MODEL_NAME} (FP16, blocks[:{max(blocks)+1}]) ...", flush=True)
    encoder, shared_bytes = load_dinov2_giant_encoder(device, blocks=blocks)
    print(f"Loaded DINOv2-G/14: shared_bytes={shared_bytes:,} ({shared_bytes / (1024**2):.2f} MiB)", flush=True)

    run_meta = {
        "model_name": GIANT_MODEL_NAME,
        "shared_bytes": shared_bytes,
        "shared_mib": round(shared_bytes / (1024**2), 3),
        "img_size": int(args.img_size),
        "blocks": list(blocks),
        "tau": float(args.tau),
        "blur_mode": args.blur_mode,
        "mtop_frac": float(args.mtop_frac),
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "batch_size": batch_size,
        "python": platform.python_version(),
        "torch": torch.__version__,
    }

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str]] = []
    for ds in datasets:
        cats = MVTEC_CATEGORIES if ds == "mvtec_ad" else VISA_CATEGORIES
        for cat in cats:
            if not cat_filter or cat in cat_filter:
                tasks.append((ds, cat))

    for idx, (ds, cat) in enumerate(tasks, start=1):
        ckpt_path = ckpt_dir / f"{ds}__{cat}.json"
        if not args.no_resume and ckpt_path.is_file():
            print(f"[{idx}/{len(tasks)}] SKIP (cached): {ds}/{cat}", flush=True)
            continue

        print(f"\n[{idx}/{len(tasks)}] Running {ds}/{cat} ...", flush=True)
        loader = load_mvtec_category if ds == "mvtec_ad" else load_visa_category
        split = loader(ds_roots[ds], cat, mask_size=DEFAULT_OUT_SIZE)

        ck, boot_draws = run_single_class_real(
            split,
            encoder,
            shared_bytes,
            device,
            img_size=args.img_size,
            blocks=blocks,
            tau=args.tau,
            batch_size=batch_size,
            workers=args.workers,
            out_size=DEFAULT_OUT_SIZE,
            blur_mode=args.blur_mode,
            mtop_frac=args.mtop_frac,
            n_bootstrap=args.bootstrap,
        )
        np.savez_compressed(ckpt_dir / f"{ds}__{cat}_boot.npz", **boot_draws)
        atomic_write_json(ckpt_path, ck)

        # Print concise live status + parity check against recorded SubspaceAD-G reference
        r_fp32 = ck["rows"]["SubspaceAD-G-FP32"]
        r_64 = ck["rows"]["Comp-LDCT-GPTQ4_64k"]
        r_128 = ck["rows"]["Comp-LDCT-GPTQ4_128k"]
        r_256 = ck["rows"]["Comp-LDCT-GPTQ4_256k"]
        r_full = ck["rows"]["Comp-LDCT-GPTQ4_full"]
        ref = SUBSPACEAD_G_REF.get(f"{ds}/{cat}")
        ref_str = ""
        if ref is not None:
            dk = r_fp32["k_top"] - int(ref["k_top_ref"])
            da = r_fp32["aupro5"] - float(ref["aupro5"])
            ref_str = f" | REF parity: k_top={r_fp32['k_top']} (ref {int(ref['k_top_ref'])}, Δ={dk:+d}), AUPRO@5={r_fp32['aupro5']:.2f}% (ref {ref['aupro5']:.2f}%, Δ={da:+.2f}pp)"
        print(
            f"  Done in {ck['train_s']+ck['test_s']:.1f}s (train {ck['train_s']:.1f}s, test {ck['test_s']:.1f}s){ref_str}\n"
            f"  AUPRO@5: FP32={r_fp32['aupro5']:.2f} ({r_fp32['raw_kib']:.0f} KiB) | "
            f"GPTQ4@64k={r_64['aupro5']:.2f} | @128k={r_128['aupro5']:.2f} | "
            f"@256k={r_256['aupro5']:.2f} | @full={r_full['aupro5']:.2f} ({r_full['raw_kib']:.0f} KiB, {r_full['compression_vs_fp32']:.1f}x)",
            flush=True,
        )

        # Rebuild incremental summary after each class (fast bootstrap=500 incrementally, full at end)
        rebuild_reports(out_dir, n_bootstrap=min(500, args.bootstrap), run_meta=run_meta)

    print("\nRebuilding final tables with full paired image-cluster bootstrap ...", flush=True)
    rebuild_reports(out_dir, n_bootstrap=args.bootstrap, run_meta=run_meta)
    print(f"ALL DONE! Summary written to: {out_dir / 'subspacead_g_compression_summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
