"""Training features on local disk instead of RAM / twice in VRAM, so every method fits a free Colab T4 (15 GB VRAM, 12.7 GB RAM).
Values are stored unchanged (same dtype): this alters memory use, never results."""
import tempfile

import numpy as np
import torch

from .paths import ROOT


class DiskList:
    """The part of `list` the methods use (append, pop(0), len, clear), with the tensors in one temporary file that vanishes with the object."""

    def __init__(self):
        d = ROOT / "results" / "_spill"
        d.mkdir(parents=True, exist_ok=True)
        self.f = tempfile.TemporaryFile(dir=d)
        self.items, self.end = [], 0

    def append(self, t):
        a = t.detach().cpu().contiguous().numpy()
        self.f.seek(self.end)
        self.f.write(a.tobytes())
        self.items.append((self.end, a.shape, a.dtype))
        self.end += a.nbytes

    def _read(self, item):
        at, shape, dt = item
        self.f.seek(at)
        return torch.from_numpy(np.frombuffer(bytearray(self.f.read(int(np.prod(shape)) * dt.itemsize)), dtype=dt).reshape(shape))

    def pop(self, i=-1):
        return self._read(self.items.pop(i))

    def clear(self):
        self.items, self.end = [], 0

    def __len__(self):
        return len(self.items)

    def vstack(self, device):
        """Same result as torch.vstack(list), without ever holding two copies."""
        n = sum(s[0] for _, s, _ in self.items)
        first = self._read(self.items[0])
        out, at = torch.empty((n, *first.shape[1:]), dtype=first.dtype, device=device), 0
        for it in self.items:
            x = self._read(it)
            out[at:at + len(x)] = x.to(device)
            at += len(x)
        self.clear()
        return out
