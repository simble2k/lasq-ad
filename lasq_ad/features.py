"""Frozen patch feature extractors for SC203 and its cross-backbone ablations.

Needs ``timm`` + ``torchvision`` + ``Pillow``. Sources (numerics unchanged):
  - ``sc203_bplus/features.py``: DINOv2-B/14-reg4 and DINOv2-S/14-reg4 at the locked
    392x392 and 784x784 input scales (mean of blocks 5..8, 0-based, no final norm),
    stored as float16 on CPU.
  - ``sc203_bplus/runners/stage8_cross_family.py``: WideResNet-50-2 (layer2 + upsampled
    layer3 with 3x3 stride-1 avgpool at 224 px, D=1536) and OpenAI CLIP ViT-B/16
    (blocks 5..8 post-norm average at 224 px, D=768).

Weight-downloading loaders are not exercised by the CPU test-suite; WRN50 aggregation
and token extraction plumbing are unit-tested on CPU.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.nn import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
BACKBONES = {
    "b14": "vit_base_patch14_reg4_dinov2.lvd142m",
    "s14": "vit_small_patch14_reg4_dinov2.lvd142m",
}
CLIP_MODEL_NAME = "vit_base_patch16_clip_224.openai"
SIZES = (392, 784)
BLOCKS = (5, 6, 7, 8)


def build_transform(
    side: int,
    preprocessing: str = "center-crop",
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
):
    """Deterministic preprocessing of the SC203 protocol ("center-crop" or "full-frame")."""
    from torchvision.transforms.v2 import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage

    if preprocessing == "center-crop":
        resize_side = round(side * 8 / 7)
        ops = [
            ToImage(),
            Resize((resize_side, resize_side), interpolation=InterpolationMode.BICUBIC, antialias=True),
            CenterCrop((side, side)),
            ToDtype(torch.float32, scale=True),
            Normalize(mean=mean, std=std),
        ]
    elif preprocessing == "full-frame":
        ops = [
            ToImage(),
            Resize((side, side), interpolation=InterpolationMode.BICUBIC, antialias=True),
            ToDtype(torch.float32, scale=True),
            Normalize(mean=mean, std=std),
        ]
    else:
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    return Compose(ops)


def load_dinov2_encoder(arch: str = "b14", device: str | torch.device = "cuda", *, max_block: int = 8):
    """Pretrained timm DINOv2 ViT truncated after ``max_block`` (inclusive), FP16, eval mode."""
    import timm

    model = timm.create_model(BACKBONES[arch], pretrained=True, dynamic_img_size=True)
    model.blocks = model.blocks[: max_block + 1]
    return model.eval().requires_grad_(False).half().to(device)


def _iter_batches(
    paths: list[Path],
    preprocessing: str,
    batch_size: int,
    *,
    sizes: tuple[int, ...] = SIZES,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    workers: int = 4,
) -> Iterable[tuple[torch.Tensor, ...]]:
    from PIL import Image

    transforms = [build_transform(s, preprocessing, mean=mean, std=std) for s in sizes]

    def _load(path: Path) -> tuple[torch.Tensor, ...]:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            return tuple(tf(rgb) for tf in transforms)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), batch_size):
            rows = list(pool.map(_load, paths[start : start + batch_size]))
            yield tuple(torch.stack([row[i] for row in rows]) for i in range(len(sizes)))


@torch.no_grad()
def extract_tokens(
    paths: list[Path],
    encoder: torch.nn.Module,
    device: str | torch.device = "cuda",
    *,
    preprocessing: str = "center-crop",
    batch_size: int = 8,
) -> list[torch.Tensor]:
    """Return ``[tokens_392 (N, 784, D), tokens_784 (N, 3136, D)]`` as CPU float16."""
    out392, out784 = [], []
    for b392, b784 in _iter_batches(paths, preprocessing, batch_size, sizes=SIZES):
        levels392 = encoder.forward_intermediates(
            b392.to(device=device, dtype=torch.float16), indices=list(BLOCKS), norm=False,
            stop_early=True, output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        toks392 = [t[0].float() for t in levels392]
        out392.append((sum(toks392) / len(toks392)).half().cpu())
        levels784 = encoder.forward_intermediates(
            b784.to(device=device, dtype=torch.float16), indices=list(BLOCKS), norm=False,
            stop_early=True, output_fmt="NLC", intermediates_only=True,
        )
        toks784 = [t.float() for t in levels784]
        out784.append((sum(toks784) / len(toks784)).half().cpu())
    return [torch.cat(out392), torch.cat(out784)]


def aggregate_wrn50_layer2_layer3(feat_l2: torch.Tensor, feat_l3: torch.Tensor) -> torch.Tensor:
    """PatchCore-style CNN aggregation: upsample layer3 to layer2 grid, 3x3 avgpool, concat -> (B, H*W, 1536)."""
    if feat_l2.ndim != 4 or feat_l3.ndim != 4:
        raise ValueError(f"Expected 4D CNN feature maps, got {tuple(feat_l2.shape)} and {tuple(feat_l3.shape)}")
    h2, w2 = int(feat_l2.shape[2]), int(feat_l2.shape[3])
    f2 = F.avg_pool2d(feat_l2.float(), kernel_size=3, stride=1, padding=1, count_include_pad=False)
    f3_up = F.interpolate(feat_l3.float(), size=(h2, w2), mode="bilinear", align_corners=False)
    f3 = F.avg_pool2d(f3_up, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    cat = torch.cat([f2, f3], dim=1)
    return cat.flatten(2).transpose(1, 2).contiguous()


def load_wrn50_encoder(device: str | torch.device = "cuda") -> torch.nn.Module:
    """Pretrained torchvision WideResNet-50-2 (IMAGENET1K_V1), FP16, eval mode."""
    from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

    return wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).eval().requires_grad_(False).half().to(device)


@torch.no_grad()
def extract_wrn50_tokens(
    paths: list[Path],
    model: torch.nn.Module,
    device: str | torch.device = "cuda",
    *,
    preprocessing: str = "center-crop",
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract ``(N, 784, 1536)`` CPU float16 patch tokens from WideResNet-50-2 at 224x224."""
    chunks: list[torch.Tensor] = []
    for (batch,) in _iter_batches(paths, preprocessing, batch_size, sizes=(224,)):
        x = batch.to(device=device, dtype=torch.float16)
        h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        f2 = model.layer2(model.layer1(h))
        f3 = model.layer3(f2)
        tok = aggregate_wrn50_layer2_layer3(f2, f3)
        chunks.append(tok.half().cpu())
    return torch.cat(chunks, dim=0)


def load_clip_vit_encoder(device: str | torch.device = "cuda", *, max_block: int = 8) -> torch.nn.Module:
    """Pretrained timm OpenAI CLIP ViT-B/16 truncated after ``max_block`` (inclusive), FP16, eval mode."""
    import timm

    model = timm.create_model(CLIP_MODEL_NAME, pretrained=True)
    model.blocks = model.blocks[: max_block + 1]
    return model.eval().requires_grad_(False).half().to(device)


@torch.no_grad()
def extract_clip_vit_tokens(
    paths: list[Path],
    model: torch.nn.Module,
    device: str | torch.device = "cuda",
    *,
    preprocessing: str = "center-crop",
    batch_size: int = 32,
    blocks: tuple[int, ...] = BLOCKS,
) -> torch.Tensor:
    """Extract ``(N, 196, 768)`` CPU float16 patch tokens from CLIP ViT-B/16 at 224x224."""
    indices = list(blocks)
    chunks: list[torch.Tensor] = []
    for (batch,) in _iter_batches(paths, preprocessing, batch_size, sizes=(224,), mean=CLIP_MEAN, std=CLIP_STD):
        x = batch.to(device=device, dtype=torch.float16)
        levels = model.forward_intermediates(
            x, indices=indices, norm=True, stop_early=True, output_fmt="NLC", intermediates_only=True,
        )
        tok = sum(t.float() for t in levels) / float(len(levels))
        chunks.append(tok.half().cpu())
    return torch.cat(chunks, dim=0)


# ==============================================================================
# Ultra-Lightweight Backbone Zoo (5.5M - 49.5M, 4-Level Grid-Synced Resolutions)
# ==============================================================================
RES_LEVEL_NAMES: tuple[str, ...] = ("low", "mid", "hi", "ultra")

LIGHTWEIGHT_BACKBONES: dict[str, dict[str, Any]] = {
    "dinov3_t16_eupe": {
        "timm_id": "vit_tiny_patch16_dinov3_qkvb.eupe_lvd1689m",
        "family": "vit",
        "params_m": 5.5,
        "fp16_mib": 11.0,
        "dim": 192,
        "stride": 16,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "mid_blocks": (5, 6, 7, 8),
        "late_blocks": (8, 9, 10, 11),
        "res_levels": (448, 640, 896, 1024),
        "requires_dinov3": True,
        "default_screen": True,
    },
    "eva02_t14": {
        "timm_id": "eva02_tiny_patch14_336.mim_in22k_ft_in1k",
        "family": "vit",
        "params_m": 5.5,
        "fp16_mib": 11.0,
        "dim": 192,
        "stride": 14,
        "mean": CLIP_MEAN,
        "std": CLIP_STD,
        "mid_blocks": (5, 6, 7, 8),
        "late_blocks": (8, 9, 10, 11),
        "res_levels": (392, 518, 784, 896),
        "requires_dinov3": False,
        "default_screen": True,
    },
    "dinov2_s14": {
        "timm_id": "vit_small_patch14_reg4_dinov2.lvd142m",
        "family": "vit",
        "params_m": 22.0,
        "fp16_mib": 42.0,
        "dim": 384,
        "stride": 14,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "mid_blocks": (5, 6, 7, 8),
        "late_blocks": (8, 9, 10, 11),
        "res_levels": (392, 518, 784, 896),
        "requires_dinov3": False,
        "default_screen": True,
    },
    "dinov3_s16": {
        "timm_id": "vit_small_patch16_dinov3.lvd1689m",
        "family": "vit",
        "params_m": 21.6,
        "fp16_mib": 41.0,
        "dim": 384,
        "stride": 16,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "mid_blocks": (5, 6, 7, 8),
        "late_blocks": (8, 9, 10, 11),
        "res_levels": (448, 640, 896, 1024),
        "requires_dinov3": True,
        "default_screen": True,
    },
    "dinov3_s16_eupe": {
        "timm_id": "vit_small_patch16_dinov3_qkvb.eupe_lvd1689m",
        "family": "vit",
        "params_m": 21.6,
        "fp16_mib": 41.0,
        "dim": 384,
        "stride": 16,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "mid_blocks": (5, 6, 7, 8),
        "late_blocks": (8, 9, 10, 11),
        "res_levels": (448, 640, 896, 1024),
        "requires_dinov3": True,
        "default_screen": True,
    },
    "dinov3_sp16": {
        "timm_id": "vit_small_plus_patch16_dinov3.lvd1689m",
        "family": "vit",
        "params_m": 28.7,
        "fp16_mib": 55.0,
        "dim": 384,
        "stride": 16,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "mid_blocks": (5, 6, 7, 8),
        "late_blocks": (8, 9, 10, 11),
        "res_levels": (448, 640, 896, 1024),
        "requires_dinov3": True,
        "default_screen": True,
    },
    "dinov3_cnxt_tiny": {
        "timm_id": "convnext_tiny.dinov3_lvd1689m",
        "family": "convnext",
        "params_m": 27.8,
        "fp16_mib": 53.0,
        "dim": 384,
        "stride": 16,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "stage_indices": (1, 2, 3),
        "res_levels": (448, 640, 896, 1024),
        "requires_dinov3": True,
        "default_screen": True,
    },
    "dinov3_cnxt_small": {
        "timm_id": "convnext_small.dinov3_lvd1689m",
        "family": "convnext",
        "params_m": 49.5,
        "fp16_mib": 95.0,
        "dim": 384,
        "stride": 16,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "stage_indices": (1, 2, 3),
        "res_levels": (448, 640, 896, 1024),
        "requires_dinov3": True,
        "default_screen": False,
    },
}

_DCT_PROJ_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _fixed_dct_project(x: torch.Tensor, out_dim: int) -> torch.Tensor:
    """Deterministic, training-free orthonormal DCT-II channel projection (..., C_in) -> (..., out_dim)."""
    c_in = int(x.shape[-1])
    if c_in == out_dim:
        return x
    key = (c_in, int(out_dim), str(x.device))
    proj = _DCT_PROJ_CACHE.get(key)
    if proj is None:
        a = torch.arange(c_in, dtype=torch.float64, device=x.device)[:, None]
        j = torch.arange(c_in, dtype=torch.float64, device=x.device)[None, :]
        t = torch.cos(math.pi * (2.0 * j + 1.0) * a / (2.0 * c_in))
        scale = torch.full((c_in, 1), math.sqrt(2.0 / c_in), dtype=torch.float64, device=x.device)
        scale[0, 0] = math.sqrt(1.0 / c_in)
        dct = (scale * t).float()
        if out_dim <= c_in:
            # Rows are orthonormal: P @ P^T = I_{out_dim}, rescale by sqrt(c_in/out_dim) to preserve RMS energy
            proj = (dct[:out_dim].T * math.sqrt(float(c_in) / float(out_dim))).contiguous()
        else:
            proj = torch.zeros((c_in, out_dim), dtype=torch.float32, device=x.device)
            proj[:, :c_in] = dct.T
        _DCT_PROJ_CACHE[key] = proj
    return x @ proj


def _per_token_rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Batch-size-invariant per-token RMS normalization (unit RMS per patch vector)."""
    return x / x.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)


@torch.no_grad()
def extract_multiblock_views(
    model: torch.nn.Module,
    spec: dict[str, Any],
    batch: torch.Tensor,
    side: int,
) -> dict[str, torch.Tensor]:
    """Extract ``'mid'``, ``'mid_late'``, and ``'late'`` patch views in ONE forward pass.

    Returns a dict mapping each view name to a float32 tensor of shape
    ``(B, (side // stride) ** 2, spec['dim'])`` on the batch device.
    """
    stride = int(spec["stride"])
    dim = int(spec["dim"])
    if side % stride != 0:
        raise ValueError(f"Input side {side} is not divisible by stride {stride}")
    grid_h = side // stride
    expected_patches = grid_h * grid_h
    family = str(spec["family"])

    if family == "vit":
        mid_blocks = tuple(int(b) for b in spec.get("mid_blocks", (5, 6, 7, 8)))
        late_blocks = tuple(int(b) for b in spec.get("late_blocks", (8, 9, 10, 11)))
        all_blocks = sorted(set(mid_blocks) | set(late_blocks))
        levels = model.forward_intermediates(
            batch,
            indices=all_blocks,
            norm=False,
            stop_early=True,
            output_fmt="NLC",
            intermediates_only=True,
        )
        by_idx: dict[int, torch.Tensor] = {}
        for b_idx, t in zip(all_blocks, levels, strict=True):
            if isinstance(t, (tuple, list)):
                t = t[0]
            if t.ndim == 4:
                t = t.flatten(2).transpose(1, 2).contiguous()
            by_idx[b_idx] = t.float()

        views = {
            "mid": sum(by_idx[b] for b in mid_blocks) / float(len(mid_blocks)),
            "mid_late": sum(by_idx[b] for b in all_blocks) / float(len(all_blocks)),
            "late": sum(by_idx[b] for b in late_blocks) / float(len(late_blocks)),
        }
    elif family == "convnext":
        stage_indices = list(spec.get("stage_indices", (1, 2, 3)))
        levels = model.forward_intermediates(
            batch,
            indices=stage_indices,
            intermediates_only=True,
        )
        if len(levels) != 3:
            raise ValueError(f"Expected 3 ConvNeXt intermediate stages {stage_indices}, got {len(levels)}")
        f1, f2, f3 = (t.float() for t in levels)
        # Align all 3 stages to exact stride-16 spatial grid (grid_h, grid_h)
        if tuple(f2.shape[-2:]) != (grid_h, grid_h):
            f2 = F.interpolate(f2, size=(grid_h, grid_h), mode="bilinear", align_corners=False)
        f1_al = F.adaptive_avg_pool2d(f1, (grid_h, grid_h)) if f1.shape[-1] >= grid_h else F.interpolate(
            f1, size=(grid_h, grid_h), mode="bilinear", align_corners=False
        )
        f3_al = F.interpolate(f3, size=(grid_h, grid_h), mode="bilinear", align_corners=False)

        t1 = f1_al.flatten(2).transpose(1, 2).contiguous()  # (B, P, C1)
        t2 = f2.flatten(2).transpose(1, 2).contiguous()     # (B, P, C2=dim)
        t3 = f3_al.flatten(2).transpose(1, 2).contiguous()  # (B, P, C3)

        tok_mid = _fixed_dct_project(t2, dim)
        tok_late = _fixed_dct_project(t3, dim)

        # Mid+Late combines fine stage-1, mid stage-2, and semantic stage-3 into exact `dim` channels
        # with batch-size-invariant per-token RMS scaling so train/test batches never couple.
        d1 = dim // 6
        d2 = dim // 2
        d3 = dim - d1 - d2
        tok_mid_late = torch.cat(
            [
                _per_token_rms_norm(_fixed_dct_project(t1, d1)),
                _per_token_rms_norm(_fixed_dct_project(t2, d2)),
                _per_token_rms_norm(_fixed_dct_project(t3, d3)),
            ],
            dim=-1,
        )
        views = {
            "mid": tok_mid,
            "mid_late": tok_mid_late,
            "late": tok_late,
        }
    else:
        raise ValueError(f"Unsupported backbone family={family!r}")

    for name, tok in views.items():
        assert tok.ndim == 3, f"View {name!r} expected 3D (B, P, D), got {tuple(tok.shape)}"
        assert tok.shape[1] == expected_patches, (
            f"View {name!r} token count mismatch at side={side}, stride={stride}: "
            f"got {tok.shape[1]}, expected {expected_patches}"
        )
        assert tok.shape[2] == dim, (
            f"View {name!r} feature dim mismatch: got {tok.shape[2]}, expected {dim}"
        )
    return views


def load_lightweight_encoder(
    arch: str,
    device: str | torch.device = "cuda",
    *,
    verify_sanity: bool = True,
) -> torch.nn.Module:
    """Load one of ``LIGHTWEIGHT_BACKBONES`` (ViT with dynamic_img_size or ConvNeXt), eval mode."""
    if arch not in LIGHTWEIGHT_BACKBONES:
        raise KeyError(f"Unknown lightweight backbone {arch!r}; valid: {sorted(LIGHTWEIGHT_BACKBONES)}")
    import timm

    spec = LIGHTWEIGHT_BACKBONES[arch]
    dev = torch.device(device)
    kwargs: dict[str, Any] = {"pretrained": True}
    if spec["family"] == "vit":
        kwargs["dynamic_img_size"] = True

    model = timm.create_model(spec["timm_id"], **kwargs)
    model = model.eval().requires_grad_(False)
    if dev.type == "cuda":
        model = model.half().to(dev)
    else:
        model = model.float().to(dev)

    if verify_sanity:
        side = int(spec["res_levels"][0])
        in_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        dummy = torch.zeros((1, 3, side, side), dtype=in_dtype, device=dev)
        with torch.no_grad():
            views = extract_multiblock_views(model, spec, dummy, side)
        for vname, tok in views.items():
            if not torch.isfinite(tok).all():
                raise RuntimeError(f"Non-finite sanity-check output for {arch} view={vname}")
    return model
