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
from pathlib import Path
from typing import Iterable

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
