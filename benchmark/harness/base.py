from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def module_bytes(m: torch.nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in [*m.parameters(), *m.buffers()]))


def module_params(m: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def rgb(p: Path) -> Image.Image:
    with Image.open(p) as im:
        return im.convert("RGB")


def batches(paths, tf, bs: int, workers: int = 4):
    """Thread-based loader (no process spawning on Windows), keeps order."""
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(paths), bs):
            yield torch.stack(list(ex.map(lambda p: tf(rgb(p)), paths[i:i + bs])))


class Method:
    """fit() sees normal training paths only; predict() returns one score and one map per path, covering `crop` of the frame."""

    name = "?"
    tier = "?"            # A compact reference | B small network | B* small network pre-trained on labelled anomalies | C accuracy upper reference
    crop = 1.0
    needs_training = False
    deviations: tuple[str, ...] = ()

    def __init__(self, frame: str = "full", smoke: bool = False, **cfg):
        self.frame, self.smoke, self.cfg = frame, smoke, cfg

    def fit(self, train: list[Path], seed: int = 0) -> None: ...

    def predict(self, paths: list[Path]) -> tuple[np.ndarray, torch.Tensor]: ...

    def memory(self) -> dict:
        """shared_bytes: frozen network reused by all classes; class_bytes: everything that must be stored again for each class."""
        ...
