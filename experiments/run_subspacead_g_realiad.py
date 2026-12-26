"""Unified RAM-safe & Disk-safe Real-IAD SubspaceAD-G compression runner (all 30 classes).

Evaluates all 12 SubspaceAD-G compression arms in a single DINOv2-G/14 (672 px, blocks 22-28) sweep:
  - Streams ONE Real-IAD category at a time from HuggingFace (or uses ``--realiad-root``), deleting
    temporary images right after checkpointing (peak disk < 10 GB instead of >100 GB).
  - Streams train batches into float64 ``OnlineCovAccumulator`` (< 20 MB RAM).
  - Writes per-arm (N_test, 256, 256) anomaly maps to ``float16`` ``np.memmap`` files on local SSD
    and evaluates arms one at a time via exact float16 histograms (peak RAM < 2.5 GB, 0 MB GPU eval VRAM).
  - Saves each class checkpoint (``realiad__<cat>.json``) atomically for instant resume and automatically
    builds consolidated summary & statistical contrast reports at the end of the run.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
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

from experiments.evaluate_realiad_subspacead_g import merge_checkpoints_to_reports  # noqa: E402
from experiments.datasets.realiad import (  # noqa: E402
    DEFAULT_HF_REPO,
    DEFAULT_HF_SUBDIR,
    REALIAD_CATEGORIES,
    cleanup_realiad_category,
    ensure_realiad_jsons,
    load_realiad_category,
    prepare_realiad_category_images,
)
from lasq_ad.bank import encode_bank, load_bank  # noqa: E402
from lasq_ad.features import IMAGENET_MEAN, IMAGENET_STD, _iter_batches  # noqa: E402
from lasq_ad.metrics import ExtendedLocalization, binary_auroc_and_ap  # noqa: E402
from lasq_ad.pca import PCASpectrum, select_basis  # noqa: E402
from lasq_ad.scoring import apply_blur, mtop1p_score  # noqa: E402
from experiments.streaming_pca import OnlineCovAccumulator  # noqa: E402

GIANT_MODEL_NAME = "vit_giant_patch14_reg4_dinov2.lvd142m"
DEFAULT_IMG_SIZE = 672
DEFAULT_BLOCKS = (22, 23, 24, 25, 26, 27, 28)
DEFAULT_TAU = 0.99
DEFAULT_OUT_SIZE = (256, 256)
DEFAULT_BLUR_MODE = "gaussian_k3_s4"
DEFAULT_MTOP_FRAC = 0.01

# Recorded SubspaceAD-G Real-IAD reference metrics from data/sota_lowmem/sota_lowmem_per_class.csv
REALIAD_SUBSPACEAD_G_REF: dict[str, dict[str, float]] = {
    "audiojack": {"aupro5": 89.92, "aupro30": 97.49, "pixel_ap": 43.48, "image_auroc": 87.27, "k_top_ref": 957, "kib_ref": 5748.0},
    "bottle_cap": {"aupro5": 97.10, "aupro30": 99.45, "pixel_ap": 45.55, "image_auroc": 92.27, "k_top_ref": 878, "kib_ref": 5274.0},
    "button_battery": {"aupro5": 83.27, "aupro30": 96.53, "pixel_ap": 51.52, "image_auroc": 89.89, "k_top_ref": 946, "kib_ref": 5682.0},
    "end_cap": {"aupro5": 95.50, "aupro30": 99.05, "pixel_ap": 35.15, "image_auroc": 89.02, "k_top_ref": 960, "kib_ref": 5766.0},
    "eraser": {"aupro5": 97.56, "aupro30": 99.58, "pixel_ap": 53.77, "image_auroc": 94.95, "k_top_ref": 975, "kib_ref": 5856.0},
    "fire_hood": {"aupro5": 93.87, "aupro30": 98.52, "pixel_ap": 50.14, "image_auroc": 88.00, "k_top_ref": 918, "kib_ref": 5514.0},
    "mint": {"aupro5": 89.09, "aupro30": 97.41, "pixel_ap": 23.24, "image_auroc": 84.67, "k_top_ref": 995, "kib_ref": 5976.0},
    "mounts": {"aupro5": 95.45, "aupro30": 98.70, "pixel_ap": 41.47, "image_auroc": 88.95, "k_top_ref": 988, "kib_ref": 5934.0},
    "pcb": {"aupro5": 92.88, "aupro30": 98.21, "pixel_ap": 56.28, "image_auroc": 90.11, "k_top_ref": 989, "kib_ref": 5940.0},
    "phone_battery": {"aupro5": 95.94, "aupro30": 99.24, "pixel_ap": 75.20, "image_auroc": 93.89, "k_top_ref": 1022, "kib_ref": 6138.0},
    "plastic_nut": {"aupro5": 97.39, "aupro30": 99.53, "pixel_ap": 41.16, "image_auroc": 90.16, "k_top_ref": 914, "kib_ref": 5490.0},
    "plastic_plug": {"aupro5": 93.63, "aupro30": 98.43, "pixel_ap": 39.60, "image_auroc": 84.73, "k_top_ref": 993, "kib_ref": 5964.0},
    "porcelain_doll": {"aupro5": 92.14, "aupro30": 98.51, "pixel_ap": 33.83, "image_auroc": 85.40, "k_top_ref": 859, "kib_ref": 5160.0},
    "regulator": {"aupro5": 94.36, "aupro30": 98.72, "pixel_ap": 43.24, "image_auroc": 76.75, "k_top_ref": 991, "kib_ref": 5952.0},
    "rolled_strip_base": {"aupro5": 96.91, "aupro30": 99.47, "pixel_ap": 43.37, "image_auroc": 97.65, "k_top_ref": 893, "kib_ref": 5364.0},
    "sim_card_set": {"aupro5": 95.62, "aupro30": 99.09, "pixel_ap": 63.57, "image_auroc": 96.34, "k_top_ref": 996, "kib_ref": 5982.0},
    "switch": {"aupro5": 90.23, "aupro30": 95.92, "pixel_ap": 50.01, "image_auroc": 95.14, "k_top_ref": 909, "kib_ref": 5460.0},
    "tape": {"aupro5": 96.95, "aupro30": 99.45, "pixel_ap": 56.97, "image_auroc": 97.33, "k_top_ref": 881, "kib_ref": 5292.0},
    "terminalblock": {"aupro5": 95.32, "aupro30": 99.01, "pixel_ap": 54.69, "image_auroc": 87.41, "k_top_ref": 985, "kib_ref": 5916.0},
    "toothbrush": {"aupro5": 57.21, "aupro30": 86.78, "pixel_ap": 28.82, "image_auroc": 84.56, "k_top_ref": 1075, "kib_ref": 6456.0},
    "toy": {"aupro5": 83.22, "aupro30": 92.61, "pixel_ap": 32.13, "image_auroc": 90.15, "k_top_ref": 1060, "kib_ref": 6366.0},
    "toy_brick": {"aupro5": 82.04, "aupro30": 94.80, "pixel_ap": 39.16, "image_auroc": 84.50, "k_top_ref": 1153, "kib_ref": 6924.0},
    "transistor1": {"aupro5": 87.80, "aupro30": 96.79, "pixel_ap": 57.79, "image_auroc": 95.96, "k_top_ref": 979, "kib_ref": 5880.0},
    "u_block": {"aupro5": 95.72, "aupro30": 99.23, "pixel_ap": 47.62, "image_auroc": 91.98, "k_top_ref": 960, "kib_ref": 5766.0},
    "usb": {"aupro5": 91.53, "aupro30": 97.22, "pixel_ap": 34.92, "image_auroc": 88.63, "k_top_ref": 978, "kib_ref": 5874.0},
    "usb_adaptor": {"aupro5": 93.80, "aupro30": 98.75, "pixel_ap": 28.48, "image_auroc": 84.98, "k_top_ref": 960, "kib_ref": 5766.0},
    "vcpill": {"aupro5": 90.52, "aupro30": 97.81, "pixel_ap": 62.51, "image_auroc": 94.74, "k_top_ref": 982, "kib_ref": 5898.0},
    "wooden_beads": {"aupro5": 92.56, "aupro30": 98.51, "pixel_ap": 48.83, "image_auroc": 90.67, "k_top_ref": 957, "kib_ref": 5748.0},
    "woodstick": {"aupro5": 93.50, "aupro30": 98.21, "pixel_ap": 59.41, "image_auroc": 91.68, "k_top_ref": 1097, "kib_ref": 6588.0},
    "zipper": {"aupro5": 90.37, "aupro30": 98.23, "pixel_ap": 47.27, "image_auroc": 98.44, "k_top_ref": 1006, "kib_ref": 6042.0},
}

# 12 high-value arms scored in ONE single-pass DINOv2-G sweep (memmap-backed, < 2.5 GB RAM on Real-IAD).
REALIAD_ARM_SPECS: tuple[dict[str, Any], ...] = (
    {"arm": "SubspaceAD-G-FP32", "group": "reference", "kind": "fp32_ref", "method": "SubspaceAD-G-FP32", "budget": "full", "budget_kib": None},
    {"arm": "PCA-FP16_full", "group": "reference", "kind": "lasq_ad", "method": "PCA-FP16", "budget": "full", "budget_kib": None},
    {"arm": "Comp-FP16_full", "group": "reference", "kind": "lasq_ad", "method": "Comp-FP16", "budget": "full", "budget_kib": None},
    {"arm": "Comp-LDCT-GPTQ4_64k", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "64k", "budget_kib": 64.0},
    {"arm": "Comp-LDCT-GPTQ4_128k", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "128k", "budget_kib": 128.0},
    {"arm": "Comp-LDCT-GPTQ4_256k", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "256k", "budget_kib": 256.0},
    {"arm": "Comp-LDCT-GPTQ4_512k", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "512k", "budget_kib": 512.0},
    {"arm": "Comp-LDCT-GPTQ4_full", "group": "proposed", "kind": "lasq_ad", "method": "Comp-LDCT-GPTQ4", "budget": "full", "budget_kib": None},
    {"arm": "Comp-INT8_256k", "group": "int8_ref", "kind": "lasq_ad", "method": "Comp-INT8", "budget": "256k", "budget_kib": 256.0},
    {"arm": "Comp-LDCT-RTN4_256k", "group": "ablation_rtn", "kind": "lasq_ad", "method": "Comp-LDCT-RTN4", "budget": "256k", "budget_kib": 256.0},
    {"arm": "PCA-LDCT-GPTQ4_256k", "group": "ablation_pca", "kind": "lasq_ad", "method": "PCA-LDCT-GPTQ4", "budget": "256k", "budget_kib": 256.0},
    {"arm": "Comp-Oracle-FP32_256k", "group": "oracle", "kind": "oracle", "method": "Comp-Oracle-FP32", "budget": "256k", "budget_kib": 256.0, "match_arm": "Comp-LDCT-GPTQ4_256k"},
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


def build_arms(
    spectrum: PCASpectrum,
    cov_f64: torch.Tensor,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    built: dict[str, dict[str, Any]] = {}
    dim = int(spectrum.dim)
    cov_trace = float(torch.trace(cov_f64).item())

    for spec in REALIAD_ARM_SPECS:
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
            loaded = load_bank(payload, device=device, true_bases=enc["true_bases"], compute_diagnostics=True)
            head = loaded["heads"][0]
            diag = loaded["diagnostics"][0]
            zip_kib = len(zlib.compress(payload, level=9)) / 1024.0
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
            m_keep = int(built[spec["match_arm"]]["m_cols"])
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
    # Clamp strictly below float16 max (65504) so extreme outlier patches stay finite in float16 memmaps
    blurred_fp16 = blurred.clamp(min=-65000.0, max=65000.0).cpu().numpy().astype(np.float16)
    return img_scores.cpu().numpy().astype(np.float32), blurred_fp16


def _float16_to_ordered_u16(arr_f16: np.ndarray) -> np.ndarray:
    """Order-preserving bijection float16 -> uint16 (exact tie preservation, -0.0 merged into +0.0)."""
    u = np.ascontiguousarray(arr_f16, dtype=np.float16).view(np.uint16).ravel()
    neg_mask = (u & np.uint16(0x8000)) != 0
    is_neg_zero = u == np.uint16(0x8000)
    out = np.where(neg_mask & (~is_neg_zero), (~u) & np.uint16(0xFFFF), u ^ np.uint16(0x8000))
    return np.where(is_neg_zero, np.uint16(0x8000), out)


def _evaluate_fp16_exact_hist(
    labels: np.ndarray,
    masks: np.ndarray,
    img_scores: np.ndarray,
    maps_fp16: np.memmap | np.ndarray,
    ev: ExtendedLocalization,
    valid_loc: np.ndarray,
) -> dict[str, float | None]:
    """Exact O(N) 65,536-bin float16 histogram evaluator (0 GPU VRAM, <100 MB RAM, ~3s on 250M pixels).

    Bit-exact (< 1e-14) match with ``lasq_ad.metrics.evaluate_predictions`` because every finite float16
    takes one of at most 65,536 distinct ordered values, preserving every tie group identically.
    """
    img_auroc, img_ap = binary_auroc_and_ap(labels, img_scores)
    flat_ids = ev.region_ids
    bg_hist = np.zeros(65536, dtype=np.int64)
    fg_count = np.zeros(65536, dtype=np.int64)
    fg_w0 = np.zeros(65536, dtype=np.float64)
    fg_w1 = np.zeros(65536, dtype=np.float64)

    def _accumulate(keys: np.ndarray, r_slice: np.ndarray) -> None:
        nonlocal bg_hist, fg_count, fg_w0, fg_w1
        is_bg = r_slice == 0
        bg_hist += np.bincount(keys[is_bg], minlength=65536)
        if not is_bg.all():
            fk = keys[~is_bg]
            fr = r_slice[~is_bg]
            fg_count += np.bincount(fk, minlength=65536)
            fg_w0 += np.bincount(fk, weights=ev.weights[0, fr], minlength=65536)
            if ev.small_count > 0:
                fg_w1 += np.bincount(fk, weights=ev.weights[1, fr], minlength=65536)

    if bool(valid_loc.all()):
        maps_flat = maps_fp16.reshape(-1)
        chunk = 16 * 1024 * 1024  # 16M pixels (~32 MB) per chunk
        n_pix = flat_ids.size
        for start in range(0, n_pix, chunk):
            end = min(n_pix, start + chunk)
            _accumulate(_float16_to_ordered_u16(maps_flat[start:end]), flat_ids[start:end])
    else:
        valid_idx = np.flatnonzero(valid_loc)
        hw = int(masks.shape[1] * masks.shape[2])
        img_chunk = max(1, (16 * 1024 * 1024) // hw)
        for pos in range(0, len(valid_idx), img_chunk):
            sub_idx = valid_idx[pos : pos + img_chunk]
            sub_maps = np.asarray(maps_fp16[sub_idx], dtype=np.float16)
            r_slice = flat_ids[pos * hw : (pos + len(sub_idx)) * hw]
            _accumulate(_float16_to_ordered_u16(sub_maps), r_slice)

    nz = np.flatnonzero((bg_hist + fg_count) > 0)[::-1]
    bg_c = bg_hist[nz].astype(np.float64)
    fg_c = fg_count[nz].astype(np.float64)
    tot_neg = float(ev.background_count)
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
        "image_auroc": img_auroc,
        "image_ap": img_ap,
        "pixel_auroc": pixel_auroc,
        "pixel_ap": pixel_ap,
        "aupro_05": _integrate(fg_w0, 0.05),
        "aupro_30": _integrate(fg_w0, 0.30),
        "small_aupro_05": _integrate(fg_w1, 0.05) if ev.small_count > 0 else None,
    }


def run_single_realiad_class(
    category: str,
    train_paths: list[Path],
    test_paths: list[Path],
    labels: np.ndarray,
    masks: np.ndarray,
    encoder: torch.nn.Module,
    shared_bytes: int,
    device: torch.device,
    *,
    gpu_name: str,
    img_size: int = DEFAULT_IMG_SIZE,
    blocks: tuple[int, ...] = DEFAULT_BLOCKS,
    tau: float = DEFAULT_TAU,
    batch_size: int = 4,
    workers: int = 4,
    out_size: tuple[int, int] = DEFAULT_OUT_SIZE,
    blur_mode: str = DEFAULT_BLUR_MODE,
    mtop_frac: float = DEFAULT_MTOP_FRAC,
    memmap_root: Path | None = None,
) -> dict[str, Any]:
    """Streaming train PCA + memmap-backed test evaluation for one Real-IAD category."""
    dim = int(getattr(encoder, "embed_dim", 1536))
    n_train = len(train_paths)
    n_test = len(test_paths)
    acc = OnlineCovAccumulator(dim=dim, device=device)

    t_tr0 = perf_counter()
    tr_done = 0
    for (batch_img,) in _iter_batches(
        train_paths,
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
        tr_done += int(batch_img.shape[0])
        if tr_done % 400 < batch_size or tr_done == n_train:
            dt = max(perf_counter() - t_tr0, 1e-6)
            print(f"    [train {category}] {tr_done}/{n_train} ({tr_done/dt:.1f} img/s)", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_s = perf_counter() - t_tr0

    spectrum, cov_f64 = acc.finalize(ev_threshold=tau)
    del acc
    built_arms = build_arms(spectrum, cov_f64, device)

    # Allocate disk-backed float16 memmaps for test anomaly maps (keeps RAM < 2.5 GB on 5,000-image classes)
    mm_dir = Path(tempfile.mkdtemp(prefix=f"sc203_mm_{category}_", dir=str(memmap_root) if memmap_root else None))
    memmaps: dict[str, np.memmap] = {}
    scores_by_arm: dict[str, np.ndarray] = {}
    try:
        for spec in REALIAD_ARM_SPECS:
            arm = spec["arm"]
            memmaps[arm] = np.memmap(
                mm_dir / f"{arm}.fp16",
                dtype=np.float16,
                mode="w+",
                shape=(n_test, out_size[0], out_size[1]),
            )
            scores_by_arm[arm] = np.empty((n_test,), dtype=np.float32)

        t_te0 = perf_counter()
        cursor = 0
        for (batch_img,) in _iter_batches(
            test_paths,
            "full-frame",
            batch_size,
            sizes=(img_size,),
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
            workers=workers,
        ):
            bsz = int(batch_img.shape[0])
            toks = forward_dinov2_giant_batch(batch_img, encoder, device, blocks=blocks)
            for spec in REALIAD_ARM_SPECS:
                arm = spec["arm"]
                sc, mp16 = score_token_batch_single_head(
                    toks,
                    built_arms[arm]["head"],
                    out_size=out_size,
                    blur_mode=blur_mode,
                    mtop_frac=mtop_frac,
                )
                scores_by_arm[arm][cursor : cursor + bsz] = sc
                memmaps[arm][cursor : cursor + bsz] = mp16
            cursor += bsz
            del toks
            if cursor % 800 < bsz or cursor == n_test:
                dt = max(perf_counter() - t_te0, 1e-6)
                print(f"    [test  {category}] {cursor}/{n_test} ({cursor/dt:.1f} img/s)", flush=True)
        for mm in memmaps.values():
            mm.flush()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        test_s = perf_counter() - t_te0

        # Free GPU bank tensors before metric evaluation so full VRAM is available for large PRO sorting
        for info in built_arms.values():
            info["head"] = None
        if device.type == "cuda":
            torch.cuda.empty_cache()

        t_ev0 = perf_counter()
        fp32_kib = float(built_arms["SubspaceAD-G-FP32"]["raw_kib"])
        valid_loc = ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1)))
        ev_hist = ExtendedLocalization(masks[valid_loc] if not bool(valid_loc.all()) else masks)
        rows: dict[str, dict[str, Any]] = {}

        for spec in REALIAD_ARM_SPECS:
            arm = spec["arm"]
            info = built_arms[arm]
            metrics = _evaluate_fp16_exact_hist(
                labels,
                masks,
                scores_by_arm[arm],
                memmaps[arm],
                ev_hist,
                valid_loc,
            )
            small_v = metrics.get("small_aupro_05")
            blocks_str = f"{blocks[0]}-{blocks[-1]}" if tuple(range(blocks[0], blocks[-1] + 1)) == tuple(blocks) else ",".join(str(b) for b in blocks)
            rows[arm] = {
                "dataset": "realiad",
                "category": category,
                "gpu": gpu_name,
                "arm": arm,
                "group": spec["group"],
                "method": spec["method"],
                "budget": spec["budget"],
                "dim": int(dim),
                "img_size": int(img_size),
                "blocks": blocks_str,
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
        eval_s = perf_counter() - t_ev0
    finally:
        for mm in memmaps.values():
            try:
                mm._mmap.close()
            except Exception:
                pass
        memmaps.clear()
        shutil.rmtree(mm_dir, ignore_errors=True)

    del built_arms, scores_by_arm, spectrum, cov_f64, ev_hist
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "dataset": "realiad",
        "category": category,
        "gpu": gpu_name,
        "n_train": int(n_train),
        "n_test": int(n_test),
        "train_s": round(float(train_s), 2),
        "test_s": round(float(test_s), 2),
        "eval_s": round(float(eval_s), 2),
        "rows": rows,
    }


def run_synthetic_smoke_test(out_dir: Path) -> int:
    """Fast CPU synthetic verification of memmap pipeline + all 12 arms + Real-IAD JSON loader."""
    print("[SMOKE TEST] Verifying memmap pipeline, all 12 Real-IAD arms, and Real-IAD JSON parser ...", flush=True)
    device = torch.device("cpu")
    torch.manual_seed(7)
    dim = 128
    side_p = 8
    n_train, n_test = 8, 12

    basis_full, _ = torch.linalg.qr(torch.randn(dim, dim))
    s_vals = torch.cat([torch.linspace(3.0, 0.3, 82), torch.linspace(0.05, 0.01, dim - 82)])

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for cat in ("audiojack", "bottle_cap"):
        acc = OnlineCovAccumulator(dim=dim, device=device)
        for _ in range(n_train):
            toks = (torch.randn(1, side_p * side_p, dim) * s_vals) @ basis_full.T
            acc.update(toks)
        spectrum, cov_f64 = acc.finalize(ev_threshold=0.99)
        built = build_arms(spectrum, cov_f64, device)

        labels = np.array([0] * 4 + [1] * (n_test - 4), dtype=np.int64)
        masks = np.zeros((n_test, 32, 32), dtype=bool)
        mm_dir = Path(tempfile.mkdtemp(prefix=f"smoke_mm_{cat}_"))
        try:
            memmaps = {
                s["arm"]: np.memmap(mm_dir / f"{s['arm']}.fp16", dtype=np.float16, mode="w+", shape=(n_test, 32, 32))
                for s in REALIAD_ARM_SPECS
            }
            scores = {s["arm"]: np.empty((n_test,), dtype=np.float32) for s in REALIAD_ARM_SPECS}
            for i in range(n_test):
                z = torch.randn(1, side_p * side_p, dim) * s_vals
                if labels[i] == 1:
                    z[0, 3 * side_p + 4, 90:] += 4.0
                    masks[i, 12:16, 16:20] = True
                toks = z @ basis_full.T
                for spec in REALIAD_ARM_SPECS:
                    arm = spec["arm"]
                    sc, mp16 = score_token_batch_single_head(toks, built[arm]["head"], out_size=(32, 32))
                    scores[arm][i : i + 1] = sc
                    memmaps[arm][i : i + 1] = mp16
            rows = {}
            fp32_kib = float(built["SubspaceAD-G-FP32"]["raw_kib"])
            valid_loc = ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1)))
            ev_hist = ExtendedLocalization(masks[valid_loc] if not bool(valid_loc.all()) else masks)
            for spec in REALIAD_ARM_SPECS:
                arm = spec["arm"]
                info = built[arm]
                m = _evaluate_fp16_exact_hist(labels, masks, scores[arm], memmaps[arm], ev_hist, valid_loc)
                rows[arm] = {
                    "dataset": "realiad", "category": cat, "gpu": "CPU",
                    "arm": arm, "group": spec["group"], "method": spec["method"], "budget": spec["budget"],
                    "dim": dim, "img_size": 112, "blocks": "22-28",
                    "shared_mib": 1573.2, "n_train": n_train, "n_test": n_test,
                    "k_top": int(info["k_top"]), "m_cols": int(info["m_cols"]), "full_m": int(info["full_m"]),
                    "side": info["side"], "raw_bytes": int(info["raw_bytes"]),
                    "raw_kib": round(float(info["raw_kib"]), 3), "zip_kib": round(float(info["zip_kib"]), 3),
                    "compression_vs_fp32": round(fp32_kib / max(float(info["raw_kib"]), 1e-6), 2),
                    "aupro5": round(float(m["aupro_05"]) * 100.0, 4),
                    "aupro30": round(float(m["aupro_30"]) * 100.0, 4),
                    "small_aupro5": "",
                    "pixel_ap": round(float(m["pixel_ap"]) * 100.0, 4),
                    "pixel_auroc": round(float(m["pixel_auroc"]) * 100.0, 4),
                    "image_auroc": round(float(m["image_auroc"]) * 100.0, 4),
                    "sin_theta_max": round(float(info["sin_theta_max"]), 6),
                    "orthonorm_fro_err": round(float(info["orthonorm_fro_err"]), 8),
                    "build_energy_ratio": round(float(info["build_energy_ratio"]), 6),
                    "encode_ms": 0.1, "load_ms": 0.1, "qr_ms": 0.1, "q_vram_kib": 10.0,
                }
            ck = {"dataset": "realiad", "category": cat, "gpu": "CPU", "n_train": n_train, "n_test": n_test, "train_s": 0.1, "test_s": 0.1, "eval_s": 0.1, "rows": rows}
            atomic_write_json(ckpt_dir / f"realiad__{cat}.json", ck)
            print(f"  [realiad/{cat}] FP32={rows['SubspaceAD-G-FP32']['aupro5']:.2f} | GPTQ4_full={rows['Comp-LDCT-GPTQ4_full']['aupro5']:.2f}", flush=True)
        finally:
            for mm in memmaps.values():
                try:
                    mm._mmap.close()
                except Exception:
                    pass
            shutil.rmtree(mm_dir, ignore_errors=True)

    outputs = merge_checkpoints_to_reports(ckpt_dir, out_dir, n_bootstrap=200)
    assert all(p.is_file() for p in outputs), outputs
    print("[SMOKE TEST] PASSED!", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified Real-IAD SubspaceAD-G compression runner (all 30 classes).")
    p.add_argument("--categories", default="", help="Optional comma-separated subset of Real-IAD classes (default: all 30)")
    p.add_argument("--work-root", default="/tmp/realiad_work", help="Temporary local SSD dir for per-category Real-IAD")
    p.add_argument("--jsons-dir", default="", help="Optional pre-extracted realiad_jsons directory (shared read-only across workers)")
    p.add_argument("--realiad-root", default="", help="Optional existing Real-IAD directory (skips HF download)")
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="HuggingFace dataset repo (default: Real-IAD/Real-IAD)")
    p.add_argument("--hf-subdir", default=DEFAULT_HF_SUBDIR, help="Subdir in HF repo (realiad_1024 or realiad_512)")
    p.add_argument("--out-dir", default="./results", help="Output & checkpoint directory")
    p.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Single-scale input resolution (default: 672)")
    p.add_argument("--blocks", default=",".join(str(b) for b in DEFAULT_BLOCKS), help="Comma-separated 0-based blocks")
    p.add_argument("--tau", type=float, default=DEFAULT_TAU, help="PCA explained variance threshold (default: 0.99)")
    p.add_argument("--batch-size", type=int, default=0, help="Batch size (0 = auto: 4 on T4, 8 on L4/A100)")
    p.add_argument("--workers", type=int, default=4, help="Image loader threads")
    p.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples for consolidated report (default: 10000)")
    p.add_argument("--keep-images", action="store_true", help="Do not delete downloaded category images after finishing")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and re-run")
    p.add_argument("--skip-report", action="store_true", help="Skip consolidated report generation at end of run (useful for multi-GPU workers)")
    p.add_argument("--smoke-test", action="store_true", help="Run fast CPU verification")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke_test:
        return run_synthetic_smoke_test(out_dir)

    blocks = tuple(int(x.strip()) for x in args.blocks.split(",") if x.strip())
    if args.categories.strip():
        categories = tuple(c.strip() for c in args.categories.split(",") if c.strip())
    else:
        categories = REALIAD_CATEGORIES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    batch_size = int(args.batch_size) if args.batch_size > 0 else (8 if vram_gb >= 20.0 else 4)

    print(
        f"=== Real-IAD SubspaceAD-G Compression ({len(categories)} classes) ===\n"
        f"Device: {gpu_name} ({vram_gb:.1f} GB VRAM) | batch_size={batch_size} | img_size={args.img_size} | blocks={blocks}\n"
        f"Categories: {', '.join(categories)}",
        flush=True,
    )

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    remaining = [c for c in categories if args.no_resume or not (ckpt_dir / f"realiad__{c}.json").is_file()]
    if not remaining:
        print(f"All {len(categories)} requested categories are ALREADY completed!", flush=True)
        if not args.skip_report:
            merge_checkpoints_to_reports(ckpt_dir, out_dir, n_bootstrap=args.bootstrap)
        return 0

    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    local_root = Path(args.realiad_root) if args.realiad_root.strip() else None

    if args.jsons_dir.strip():
        jsons_dir = Path(args.jsons_dir.strip())
    else:
        jsons_dir = ensure_realiad_jsons(work_root, local_root=local_root, hf_repo=args.hf_repo)

    print(f"Loading {GIANT_MODEL_NAME} (FP16, blocks[:{max(blocks)+1}]) ...", flush=True)
    encoder, shared_bytes = load_dinov2_giant_encoder(device, blocks=blocks)
    print(f"Loaded DINOv2-G/14: shared_bytes={shared_bytes:,} ({shared_bytes / (1024**2):.2f} MiB)", flush=True)

    mm_root = work_root / "_memmaps"
    mm_root.mkdir(parents=True, exist_ok=True)

    for idx, cat in enumerate(categories, start=1):
        ckpt_path = ckpt_dir / f"realiad__{cat}.json"
        if not args.no_resume and ckpt_path.is_file():
            print(f"[{idx}/{len(categories)}] SKIP (cached): realiad/{cat}", flush=True)
            continue

        print(f"\n[{idx}/{len(categories)}] Starting realiad/{cat} ...", flush=True)
        cat_img_dir, should_cleanup = prepare_realiad_category_images(
            cat,
            work_root,
            local_root=local_root,
            hf_repo=args.hf_repo,
            hf_subdir=args.hf_subdir,
        )
        try:
            split = load_realiad_category(cat_img_dir, jsons_dir, cat, mask_size=DEFAULT_OUT_SIZE)
            print(f"  Loaded split: train={len(split.train_paths)} | test={len(split.test_paths)}", flush=True)

            ck = run_single_realiad_class(
                cat,
                split.train_paths,
                split.test_paths,
                split.labels,
                split.masks,
                encoder,
                shared_bytes,
                device,
                gpu_name=gpu_name,
                img_size=args.img_size,
                blocks=blocks,
                tau=args.tau,
                batch_size=batch_size,
                workers=args.workers,
                out_size=DEFAULT_OUT_SIZE,
                blur_mode=DEFAULT_BLUR_MODE,
                mtop_frac=DEFAULT_MTOP_FRAC,
                memmap_root=mm_root,
            )
            atomic_write_json(ckpt_path, ck)

            r_fp32 = ck["rows"]["SubspaceAD-G-FP32"]
            r_64 = ck["rows"]["Comp-LDCT-GPTQ4_64k"]
            r_128 = ck["rows"]["Comp-LDCT-GPTQ4_128k"]
            r_256 = ck["rows"]["Comp-LDCT-GPTQ4_256k"]
            r_full = ck["rows"]["Comp-LDCT-GPTQ4_full"]
            ref = REALIAD_SUBSPACEAD_G_REF.get(cat)
            ref_str = ""
            if ref is not None:
                dk = r_fp32["k_top"] - int(ref["k_top_ref"])
                da = r_fp32["aupro5"] - float(ref["aupro5"])
                ref_str = f" | REF parity: k_top={r_fp32['k_top']} (ref {int(ref['k_top_ref'])}, Δ={dk:+d}), AUPRO@5={r_fp32['aupro5']:.2f}% (ref {ref['aupro5']:.2f}%, Δ={da:+.2f}pp)"

            tot_s = ck["train_s"] + ck["test_s"] + ck["eval_s"]
            print(
                f"  Done in {tot_s/60.0:.1f} min (train {ck['train_s']:.0f}s, test {ck['test_s']:.0f}s, eval {ck['eval_s']:.0f}s){ref_str}\n"
                f"  AUPRO@5: FP32={r_fp32['aupro5']:.2f} ({r_fp32['raw_kib']:.0f} KiB) | "
                f"GPTQ4@64k={r_64['aupro5']:.2f} | @128k={r_128['aupro5']:.2f} | "
                f"@256k={r_256['aupro5']:.2f} | @full={r_full['aupro5']:.2f} ({r_full['raw_kib']:.0f} KiB, {r_full['compression_vs_fp32']:.1f}x)",
                flush=True,
            )
        finally:
            if should_cleanup and not args.keep_images:
                cleanup_realiad_category(work_root, cat)

    if not args.skip_report:
        merge_checkpoints_to_reports(ckpt_dir, out_dir, n_bootstrap=args.bootstrap)
    print("\nREAL-IAD SUBSPACEAD-G RUN COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
