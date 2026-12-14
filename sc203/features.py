"""Frozen DINOv2 patch features at two input scales (needs ``timm`` + ``torchvision``).

Source: sc203_bplus/features.py, reduced to the path used by the final models
(``include_v1_v2=False``): DINOv2-B/14-reg4, inputs 392x392 and 784x784, the
mean of blocks 5..8 (0-based, no final norm), tokens stored as float16 on CPU.

Not exercised by the CPU test-suite (it downloads ~350 MB of weights);
everything downstream (PCA, encoding, scoring) is.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKBONES = {
    "b14": "vit_base_patch14_reg4_dinov2.lvd142m",
    "s14": "vit_small_patch14_reg4_dinov2.lvd142m",
}
SIZES = (392, 784)
BLOCKS = (5, 6, 7, 8)


def build_transform(side: int, preprocessing: str = "center-crop"):
    """Deterministic preprocessing of the SC203 protocol ("center-crop" or "full-frame")."""
    from torchvision.transforms.v2 import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage

    if preprocessing == "center-crop":
        resize_side = round(side * 8 / 7)
        ops = [
            ToImage(),
            Resize((resize_side, resize_side), interpolation=InterpolationMode.BICUBIC, antialias=True),
            CenterCrop((side, side)),
            ToDtype(torch.float32, scale=True),
            Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    elif preprocessing == "full-frame":
        ops = [
            ToImage(),
            Resize((side, side), interpolation=InterpolationMode.BICUBIC, antialias=True),
            ToDtype(torch.float32, scale=True),
            Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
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


def _iter_batches(paths: list[Path], preprocessing: str, batch_size: int, workers: int = 4) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    from PIL import Image

    tf392, tf784 = build_transform(392, preprocessing), build_transform(784, preprocessing)

    def _load(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            return tf392(rgb), tf784(rgb)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), batch_size):
            pairs = list(pool.map(_load, paths[start : start + batch_size]))
            yield torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])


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
    for b392, b784 in _iter_batches(paths, preprocessing, batch_size):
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
