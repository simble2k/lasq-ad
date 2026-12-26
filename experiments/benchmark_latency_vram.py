"""Single-GPU latency & peak VRAM benchmark on one fixed device (100 images, batch=1).

Eliminates mixed T4/L4 timing bias by profiling every method on the exact same GPU/CPU,
using the exact same 100 images (default: mvtec_ad/bottle), with warmup and CUDA sync:
  - Class switch / bank load time (p50 & p95 ms over 25 cold reloads)
  - Feature extraction (backbone ms/img)
  - Scoring + upsample + blur (ms/img)
  - End-to-end latency (p50, p95 ms/img, FPS)
  - Peak allocated VRAM (MiB) via ``torch.cuda.max_memory_allocated()``

Runtime: ~5–10 minutes on a single GPU.
"""

from __future__ import annotations

import argparse
import csv
import io
import gc
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def _ensure_repo_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


_ensure_repo_on_path()

from experiments.datasets.mvtec_visa import ensure_official_dataset, find_mvtec_root, load_mvtec_category  # noqa: E402
from experiments.run_subspacead_g_dev27 import (  # noqa: E402
    DEFAULT_BLOCKS as GIANT_BLOCKS,
    DEFAULT_IMG_SIZE as GIANT_IMG_SIZE,
    atomic_write_json,
    atomic_write_text,
    forward_dinov2_giant_batch,
    load_dinov2_giant_encoder,
    score_token_batch_single_head,
)
from lasq_ad.bank import encode_bank, load_bank  # noqa: E402
from lasq_ad.features import (  # noqa: E402
    BLOCKS as DINO_B_BLOCKS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SIZES as DINO_B_SIZES,
    build_transform,
    load_dinov2_encoder,
)
from lasq_ad.pca import select_basis  # noqa: E402
from lasq_ad.scoring import apply_blur, mtop1p_score, score_multiscale_bank  # noqa: E402
from experiments.streaming_pca import OnlineCovAccumulator  # noqa: E402


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_vram(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _load_pil_images(paths: list[Path], n_images: int) -> list[Image.Image]:
    imgs: list[Image.Image] = []
    for i in range(n_images):
        p = paths[i % len(paths)]
        with Image.open(p) as im:
            imgs.append(im.convert("RGB").copy())
    return imgs


def _synthetic_pil_images(n_images: int) -> list[Image.Image]:
    rng = np.random.default_rng(0)
    imgs: list[Image.Image] = []
    for _ in range(n_images):
        arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        imgs.append(Image.fromarray(arr, mode="RGB"))
    return imgs


def _pct_summary(times_ms: list[float]) -> tuple[float, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


@torch.no_grad()
def _forward_dinov2_multiscale_one(
    x392: torch.Tensor,
    x784: torch.Tensor,
    encoder: torch.nn.Module,
    device: torch.device,
) -> list[torch.Tensor]:
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    outs: list[torch.Tensor] = []
    for x in (x392, x784):
        levels = encoder.forward_intermediates(
            x.to(device=device, dtype=dtype),
            indices=list(DINO_B_BLOCKS),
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


def benchmark_dinov2_two_scale_family(
    arch: str,
    arm_configs: list[tuple[str, str, float | None]],
    train_imgs: list[Image.Image],
    test_imgs: list[Image.Image],
    device: torch.device,
    *,
    warmup: int = 10,
    n_switch_reps: int = 25,
) -> list[dict[str, Any]]:
    """Benchmark DINOv2-B/14 or DINOv2-S/14 two-scale (392+784) arms on the exact same device."""
    _reset_vram(device)
    encoder = load_dinov2_encoder(arch=arch, device=device, max_block=8)
    if device.type == "cpu":
        encoder = encoder.float()
    shared_bytes = sum(p.numel() * p.element_size() for p in encoder.parameters())
    dim = int(getattr(encoder, "embed_dim", 768 if arch == "b14" else 384))

    tf392 = build_transform(DINO_B_SIZES[0], "full-frame")
    tf784 = build_transform(DINO_B_SIZES[1], "full-frame")

    # Fit exact online PCA on train_imgs (cap at 64 train images for fast benchmark setup)
    accs = [OnlineCovAccumulator(dim=dim, device=device), OnlineCovAccumulator(dim=dim, device=device)]
    for im in train_imgs[:64]:
        t392 = tf392(im).unsqueeze(0)
        t784 = tf784(im).unsqueeze(0)
        toks = _forward_dinov2_multiscale_one(t392, t784, encoder, device)
        accs[0].update(toks[0])
        accs[1].update(toks[1])
    spectra, covs = [], []
    for acc in accs:
        sp, cv = acc.finalize(ev_threshold=0.99)
        spectra.append(sp)
        covs.append(cv)
    del accs

    # Pre-tensorize test images so timing measures pure GPU/model inference (not JPEG decode jitter)
    test_tensors = [(tf392(im).unsqueeze(0), tf784(im).unsqueeze(0)) for im in test_imgs]

    results: list[dict[str, Any]] = []
    for label, method, budget_kib in arm_configs:
        side_override = "minor" if method.startswith("Comp-") else ("top" if method.startswith("PCA-") else None)
        enc = encode_bank(
            spectra,
            method,
            budget_kib=budget_kib,
            covs=covs,
            use_qr=True,
            side_mode=side_override,
        )
        payload = enc["payload"]
        raw_kib = float(enc["raw_bytes"]) / 1024.0

        # Measure class-switch load time (deserialize + dequant/DCT + QR)
        switch_ms: list[float] = []
        loaded = None
        for r in range(n_switch_reps + 3):
            loaded = load_bank(payload, device=device, compute_diagnostics=False)
            if r >= 3:
                switch_ms.append(float(loaded["load_ms"]))
        sw_p50, sw_p95 = _pct_summary(switch_ms)

        # Reset peak VRAM right before end-to-end loop (keep model + loaded bank resident)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        bb_ms: list[float] = []
        sc_ms: list[float] = []
        e2e_ms: list[float] = []

        for idx, (x392, x784) in enumerate(test_tensors):
            _sync(device)
            t0 = perf_counter()
            toks = _forward_dinov2_multiscale_one(x392, x784, encoder, device)
            _sync(device)
            t1 = perf_counter()
            _ = score_multiscale_bank(toks, loaded, device, out_size=(256, 256), blur_mode="gaussian_k3_s4")
            _sync(device)
            t2 = perf_counter()
            if idx >= warmup:
                bb_ms.append((t1 - t0) * 1000.0)
                sc_ms.append((t2 - t1) * 1000.0)
                e2e_ms.append((t2 - t0) * 1000.0)

        peak_mib = _peak_vram_mib(device)
        bb_p50, _ = _pct_summary(bb_ms)
        sc_p50, _ = _pct_summary(sc_ms)
        e2e_p50, e2e_p95 = _pct_summary(e2e_ms)
        results.append({
            "method": label,
            "shared_mib": round(shared_bytes / (1024.0 * 1024.0), 2),
            "per_class_kib": round(raw_kib, 2),
            "switch_p50_ms": round(sw_p50, 3),
            "switch_p95_ms": round(sw_p95, 3),
            "backbone_p50_ms": round(bb_p50, 2),
            "scoring_p50_ms": round(sc_p50, 2),
            "e2e_p50_ms": round(e2e_p50, 2),
            "e2e_p95_ms": round(e2e_p95, 2),
            "fps": round(1000.0 / max(e2e_p50, 1e-6), 2),
            "peak_vram_mib": round(peak_mib, 1),
        })
        del loaded

    del encoder, spectra, covs, test_tensors
    _reset_vram(device)
    return results


def benchmark_subspacead_g_family(
    train_imgs: list[Image.Image],
    test_imgs: list[Image.Image],
    device: torch.device,
    *,
    warmup: int = 10,
    n_switch_reps: int = 25,
) -> list[dict[str, Any]]:
    """Benchmark SubspaceAD-G FP32 + compressed Comp-LDCT-GPTQ4 arms on the exact same device."""
    _reset_vram(device)
    encoder, shared_bytes = load_dinov2_giant_encoder(device, blocks=GIANT_BLOCKS)
    dim = int(getattr(encoder, "embed_dim", 1536))
    tf672 = build_transform(GIANT_IMG_SIZE, "full-frame")

    acc = OnlineCovAccumulator(dim=dim, device=device)
    for im in train_imgs[:64]:
        toks = forward_dinov2_giant_batch(tf672(im).unsqueeze(0), encoder, device, blocks=GIANT_BLOCKS)
        acc.update(toks)
    spectrum, cov_f64 = acc.finalize(ev_threshold=0.99)
    del acc

    test_tensors = [tf672(im).unsqueeze(0) for im in test_imgs]

    arms: list[tuple[str, str, float | None]] = [
        ("SubspaceAD-G FP32 (DINOv2-G, 672)", "fp32_ref", None),
        ("SubspaceAD-G + Comp-LDCT-GPTQ4 @ 256 KiB", "Comp-LDCT-GPTQ4", 256.0),
        ("SubspaceAD-G + Comp-LDCT-GPTQ4 full", "Comp-LDCT-GPTQ4", None),
    ]

    results: list[dict[str, Any]] = []
    for label, method, budget_kib in arms:
        if method == "fp32_ref":
            side, u_top, _ = select_basis(spectrum, "top")
            raw_kib = ((u_top.shape[1] + 1) * dim * 4) / 1024.0
            mu_cpu = spectrum.mu.contiguous()
            u_cpu = u_top.contiguous()
            switch_ms: list[float] = []
            head = None
            for r in range(n_switch_reps + 3):
                _sync(device)
                t0 = perf_counter()
                head = {
                    "mu": mu_cpu.to(device=device, dtype=torch.float32),
                    "Q": u_cpu.to(device=device, dtype=torch.float32),
                    "side": side,
                    "dim": dim,
                    "m": int(u_cpu.shape[1]),
                    "codec": "fp32",
                }
                _sync(device)
                if r >= 3:
                    switch_ms.append((perf_counter() - t0) * 1000.0)
        else:
            enc = encode_bank(
                [spectrum],
                method,
                budget_kib=budget_kib,
                covs=[cov_f64],
                use_qr=True,
                side_mode="minor",
                scale_weights=(1.0,),
            )
            payload = enc["payload"]
            raw_kib = float(enc["raw_bytes"]) / 1024.0
            switch_ms = []
            head = None
            for r in range(n_switch_reps + 3):
                loaded = load_bank(payload, device=device, compute_diagnostics=False)
                head = loaded["heads"][0]
                if r >= 3:
                    switch_ms.append(float(loaded["load_ms"]))

        sw_p50, sw_p95 = _pct_summary(switch_ms)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        bb_ms, sc_ms, e2e_ms = [], [], []
        for idx, x in enumerate(test_tensors):
            _sync(device)
            t0 = perf_counter()
            toks = forward_dinov2_giant_batch(x, encoder, device, blocks=GIANT_BLOCKS)
            _sync(device)
            t1 = perf_counter()
            _ = score_token_batch_single_head(toks, head, out_size=(256, 256), blur_mode="gaussian_k3_s4")
            _sync(device)
            t2 = perf_counter()
            if idx >= warmup:
                bb_ms.append((t1 - t0) * 1000.0)
                sc_ms.append((t2 - t1) * 1000.0)
                e2e_ms.append((t2 - t0) * 1000.0)

        peak_mib = _peak_vram_mib(device)
        bb_p50, _ = _pct_summary(bb_ms)
        sc_p50, _ = _pct_summary(sc_ms)
        e2e_p50, e2e_p95 = _pct_summary(e2e_ms)
        results.append({
            "method": label,
            "shared_mib": round(shared_bytes / (1024.0 * 1024.0), 2),
            "per_class_kib": round(raw_kib, 2),
            "switch_p50_ms": round(sw_p50, 3),
            "switch_p95_ms": round(sw_p95, 3),
            "backbone_p50_ms": round(bb_p50, 2),
            "scoring_p50_ms": round(sc_p50, 2),
            "e2e_p50_ms": round(e2e_p50, 2),
            "e2e_p95_ms": round(e2e_p95, 2),
            "fps": round(1000.0 / max(e2e_p50, 1e-6), 2),
            "peak_vram_mib": round(peak_mib, 1),
        })

    del encoder, spectrum, cov_f64, test_tensors
    _reset_vram(device)
    return results


@torch.no_grad()
def benchmark_patchcore_wrn50(
    test_imgs: list[Image.Image],
    device: torch.device,
    *,
    coreset_kib: float = 14865.9,
    warmup: int = 10,
    n_switch_reps: int = 25,
) -> dict[str, Any]:
    """Benchmark PatchCore WRN50 1% (224px, layer2+layer3 D=1536, kNN scoring against 1% coreset)."""
    import torchvision.models as tvm

    _reset_vram(device)
    weights = tvm.Wide_ResNet50_2_Weights.IMAGENET1K_V1
    model = tvm.wide_resnet50_2(weights=weights).eval().requires_grad_(False).to(device)
    shared_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    feats: dict[str, torch.Tensor] = {}
    h2 = model.layer2.register_forward_hook(lambda _m, _i, o: feats.__setitem__("l2", o))
    h3 = model.layer3.register_forward_hook(lambda _m, _i, o: feats.__setitem__("l3", o))

    dim = 1536
    # Number of FP32 coreset vectors matching mvtec_ad average per-class bank (14,866 KiB)
    n_mem = max(128, int(round(coreset_kib * 1024.0 / (dim * 4))))
    bank_cpu = torch.randn((n_mem, dim), dtype=torch.float32)

    switch_ms: list[float] = []
    bank_gpu = None
    for r in range(n_switch_reps + 3):
        _sync(device)
        t0 = perf_counter()
        bank_gpu = bank_cpu.to(device=device, non_blocking=False)
        _sync(device)
        if r >= 3:
            switch_ms.append((perf_counter() - t0) * 1000.0)
    sw_p50, sw_p95 = _pct_summary(switch_ms)

    tf224 = build_transform(224, "full-frame")
    test_tensors = [tf224(im).unsqueeze(0) for im in test_imgs]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    bb_ms, sc_ms, e2e_ms = [], [], []
    for idx, x in enumerate(test_tensors):
        _sync(device)
        t0 = perf_counter()
        _ = model(x.to(device))
        l2 = F.avg_pool2d(feats["l2"], 3, stride=1, padding=1)
        l3 = F.interpolate(F.avg_pool2d(feats["l3"], 3, stride=1, padding=1), size=l2.shape[-2:], mode="bilinear", align_corners=False)
        patch = torch.cat([l2, l3], dim=1).permute(0, 2, 3, 1).reshape(-1, dim)
        _sync(device)
        t1 = perf_counter()
        dists = torch.cdist(patch, bank_gpu, p=2)
        min_d = dists.min(dim=1).values.reshape(1, 1, l2.shape[-2], l2.shape[-1])
        amap = apply_blur(F.interpolate(min_d, size=(256, 256), mode="bilinear", align_corners=False), "gaussian_k3_s4")
        _ = amap.amax()
        _sync(device)
        t2 = perf_counter()
        if idx >= warmup:
            bb_ms.append((t1 - t0) * 1000.0)
            sc_ms.append((t2 - t1) * 1000.0)
            e2e_ms.append((t2 - t0) * 1000.0)

    peak_mib = _peak_vram_mib(device)
    h2.remove()
    h3.remove()
    bb_p50, _ = _pct_summary(bb_ms)
    sc_p50, _ = _pct_summary(sc_ms)
    e2e_p50, e2e_p95 = _pct_summary(e2e_ms)
    del model, bank_gpu, bank_cpu, test_tensors
    _reset_vram(device)
    return {
        "method": "PatchCore WRN50 1% (224)",
        "shared_mib": round(shared_bytes / (1024.0 * 1024.0), 2),
        "per_class_kib": round(coreset_kib, 2),
        "switch_p50_ms": round(sw_p50, 3),
        "switch_p95_ms": round(sw_p95, 3),
        "backbone_p50_ms": round(bb_p50, 2),
        "scoring_p50_ms": round(sc_p50, 2),
        "e2e_p50_ms": round(e2e_p50, 2),
        "e2e_p95_ms": round(e2e_p95, 2),
        "fps": round(1000.0 / max(e2e_p50, 1e-6), 2),
        "peak_vram_mib": round(peak_mib, 1),
    }


@torch.no_grad()
def benchmark_stfpm_mobilenetv2(
    test_imgs: list[Image.Image],
    device: torch.device,
    *,
    warmup: int = 10,
    n_switch_reps: int = 25,
) -> dict[str, Any]:
    """Benchmark STFPM-MobileNetV2 (frozen teacher + per-class student truncated at stage 13, 256px)."""
    import torchvision.models as tvm

    _reset_vram(device)
    weights = tvm.MobileNet_V2_Weights.IMAGENET1K_V1
    teacher = tvm.mobilenet_v2(weights=weights).features[:14].eval().requires_grad_(False).to(device)
    student = tvm.mobilenet_v2(weights=None).features[:14].eval().requires_grad_(False).to(device)
    shared_bytes = sum(p.numel() * p.element_size() for p in teacher.parameters())
    student_bytes = sum(p.numel() * p.element_size() for p in student.parameters())

    student_sd_cpu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    switch_ms: list[float] = []
    for r in range(n_switch_reps + 3):
        _sync(device)
        t0 = perf_counter()
        student.load_state_dict({k: v.to(device) for k, v in student_sd_cpu.items()})
        _sync(device)
        if r >= 3:
            switch_ms.append((perf_counter() - t0) * 1000.0)
    sw_p50, sw_p95 = _pct_summary(switch_ms)

    def _run_stages(net: torch.nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
        outs = []
        h = x
        for i, layer in enumerate(net):
            h = layer(h)
            if i in (3, 6, 13):
                outs.append(h)
        return outs

    tf256 = build_transform(256, "full-frame")
    test_tensors = [tf256(im).unsqueeze(0) for im in test_imgs]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    bb_ms, sc_ms, e2e_ms = [], [], []
    for idx, x in enumerate(test_tensors):
        _sync(device)
        t0 = perf_counter()
        xd = x.to(device)
        t_feats = _run_stages(teacher, xd)
        s_feats = _run_stages(student, xd)
        _sync(device)
        t1 = perf_counter()
        amap = torch.ones((1, 1, 256, 256), device=device, dtype=torch.float32)
        for tf, sf in zip(t_feats, s_feats, strict=True):
            diff = 0.5 * (F.normalize(tf, dim=1) - F.normalize(sf, dim=1)).square().sum(dim=1, keepdim=True)
            amap = amap * F.interpolate(diff, size=(256, 256), mode="bilinear", align_corners=False)
        _ = amap.amax()
        _sync(device)
        t2 = perf_counter()
        if idx >= warmup:
            bb_ms.append((t1 - t0) * 1000.0)
            sc_ms.append((t2 - t1) * 1000.0)
            e2e_ms.append((t2 - t0) * 1000.0)

    peak_mib = _peak_vram_mib(device)
    bb_p50, _ = _pct_summary(bb_ms)
    sc_p50, _ = _pct_summary(sc_ms)
    e2e_p50, e2e_p95 = _pct_summary(e2e_ms)
    del teacher, student, student_sd_cpu, test_tensors
    _reset_vram(device)
    return {
        "method": "STFPM-MobileNetV2 (256)",
        "shared_mib": round(shared_bytes / (1024.0 * 1024.0), 2),
        "per_class_kib": round(student_bytes / 1024.0, 2),
        "switch_p50_ms": round(sw_p50, 3),
        "switch_p95_ms": round(sw_p95, 3),
        "backbone_p50_ms": round(bb_p50, 2),
        "scoring_p50_ms": round(sc_p50, 2),
        "e2e_p50_ms": round(e2e_p50, 2),
        "e2e_p95_ms": round(e2e_p95, 2),
        "fps": round(1000.0 / max(e2e_p50, 1e-6), 2),
        "peak_vram_mib": round(peak_mib, 1),
    }


def write_outputs(out_dir: Path, rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(out_dir / "latency_vram_same_gpu.csv", buf.getvalue())

    md = [
        f"# Single-Device Latency & Peak VRAM Benchmark ({meta['gpu_name']})",
        "",
        f"Measured on one fixed device (`{meta['gpu_name']}`), batch=1, `{meta['n_timed']}` timed images (+ `{meta['warmup']}` warmup) from `{meta['source']}`, class-switch over `{meta['n_switch_reps']}` cold reloads.",
        "",
        "| Method | Shared MiB | Per-class KiB | Switch p50 (ms) | Backbone p50 (ms) | Scoring p50 (ms) | Total p50 (ms) | FPS | Peak VRAM (MiB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md.append(
            f"| {r['method']} | {r['shared_mib']:.1f} | {r['per_class_kib']:.1f} | "
            f"{r['switch_p50_ms']:.2f} | {r['backbone_p50_ms']:.2f} | {r['scoring_p50_ms']:.2f} | "
            f"**{r['e2e_p50_ms']:.2f}** | {r['fps']:.1f} | {r['peak_vram_mib']:.1f} |"
        )
    atomic_write_text(out_dir / "latency_vram_same_gpu.md", "\n".join(md) + "\n")
    atomic_write_json(out_dir / "latency_vram_metadata.json", meta)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Same-GPU latency & peak VRAM benchmark (100 images, batch=1).")
    p.add_argument("--data-root", default="./datasets", help="Dataset root directory")
    p.add_argument("--mvtec-root", default="", help="Optional explicit MVTec AD root")
    p.add_argument("--category", default="bottle", help="MVTec AD category for real benchmark images")
    p.add_argument("--out-dir", default="./outputs/latency_vram", help="Output directory")
    p.add_argument("--n-images", type=int, default=100, help="Number of timed images (default: 100)")
    p.add_argument("--warmup", type=int, default=10, help="Warmup images (default: 10)")
    p.add_argument("--switch-reps", type=int, default=25, help="Class-switch timing reps (default: 25)")
    p.add_argument("--skip-giant", action="store_true", help="Skip DINOv2-G entries")
    p.add_argument("--synthetic-only", action="store_true", help="Skip downloading MVTec AD and benchmark on 256x256 synthetic RGB tensors (identical GPU timing/VRAM, 0s download)")
    p.add_argument("--smoke-test", action="store_true", help="Fast CPU synthetic test of report formatting")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)

    if args.smoke_test:
        dummy_rows = [{
            "method": "Comp-LDCT-GPTQ4 @ 64 KiB (smoke)",
            "shared_mib": 124.6,
            "per_class_kib": 64.0,
            "switch_p50_ms": 2.5,
            "switch_p95_ms": 2.8,
            "backbone_p50_ms": 18.0,
            "scoring_p50_ms": 4.8,
            "e2e_p50_ms": 22.8,
            "e2e_p95_ms": 24.0,
            "fps": 43.9,
            "peak_vram_mib": 0.0,
        }]
        write_outputs(out_dir, dummy_rows, {"gpu_name": "CPU (smoke)", "n_timed": 10, "warmup": 2, "n_switch_reps": 5, "source": "synthetic"})
        print("[SMOKE TEST] latency_vram_same_gpu.md written cleanly.", flush=True)
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({platform.processor()})"
    print(f"Benchmarking on single device: {gpu_name}", flush=True)

    # Load real MVTec bottle images (or use synthetic RGB if --synthetic-only / dataset absent)
    mvtec_root = None
    if not args.synthetic_only:
        mvtec_root = Path(args.mvtec_root) if args.mvtec_root else find_mvtec_root([Path(args.data_root), Path("./datasets")])
        if mvtec_root is None:
            try:
                mvtec_root = ensure_official_dataset("mvtec_ad", dest_root=Path(args.data_root))
            except Exception:
                mvtec_root = None

    total_needed = args.n_images + args.warmup
    if mvtec_root is not None:
        split = load_mvtec_category(mvtec_root, args.category)
        train_imgs = _load_pil_images(split.train_paths, min(64, len(split.train_paths)))
        test_imgs = _load_pil_images(split.test_paths + split.train_paths, total_needed)
        source_label = f"mvtec_ad/{args.category}"
    else:
        train_imgs = _synthetic_pil_images(16)
        test_imgs = _synthetic_pil_images(total_needed)
        source_label = "synthetic_rgb"

    rows: list[dict[str, Any]] = []

    print("[1/5] DINOv2-B/14 (392+784): Comp-LDCT-GPTQ4 @ 64k, Comp-INT8 @ 256k, PCA-FP16 full ...", flush=True)
    rows.extend(benchmark_dinov2_two_scale_family(
        "b14",
        [
            ("Comp-LDCT-GPTQ4 @ 64 KiB (DINOv2-B, 392+784)", "Comp-LDCT-GPTQ4", 64.0),
            ("Comp-INT8 @ 256 KiB (DINOv2-B, 392+784)", "Comp-INT8", 256.0),
            ("PCA-FP16 full (DINOv2-B, 392+784)", "PCA-FP16", None),
        ],
        train_imgs, test_imgs, device, warmup=args.warmup, n_switch_reps=args.switch_reps,
    ))

    print("[2/5] DINOv2-S/14 (392+784): Comp-LDCT-GPTQ4 full rank (<= 64 KiB cap) ...", flush=True)
    rows.extend(benchmark_dinov2_two_scale_family(
        "s14",
        [
            ("Comp-LDCT-GPTQ4 full rank, <= 64 KiB cap (DINOv2-S, 392+784)", "Comp-LDCT-GPTQ4", 64.0),
        ],
        train_imgs, test_imgs, device, warmup=args.warmup, n_switch_reps=args.switch_reps,
    ))

    if not args.skip_giant:
        print("[3/5] DINOv2-G/14 (672): SubspaceAD-G FP32 + Comp-LDCT-GPTQ4 @ 256k & full ...", flush=True)
        rows.extend(benchmark_subspacead_g_family(
            train_imgs, test_imgs, device, warmup=args.warmup, n_switch_reps=args.switch_reps,
        ))

    print("[4/5] PatchCore WRN50 1% (224) ...", flush=True)
    rows.append(benchmark_patchcore_wrn50(test_imgs, device, warmup=args.warmup, n_switch_reps=args.switch_reps))

    print("[5/5] STFPM-MobileNetV2 (256) ...", flush=True)
    rows.append(benchmark_stfpm_mobilenetv2(test_imgs, device, warmup=args.warmup, n_switch_reps=args.switch_reps))

    meta = {
        "gpu_name": gpu_name,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "n_timed": int(args.n_images),
        "warmup": int(args.warmup),
        "n_switch_reps": int(args.switch_reps),
        "source": source_label,
    }
    write_outputs(out_dir, rows, meta)
    print("\n" + (out_dir / "latency_vram_same_gpu.md").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
