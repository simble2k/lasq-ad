"""The block-wise metrics must equal the team's own implementation, with many ties, few ties, small blocks and unmasked anomalies."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.evaluate import evaluate, f1max, pixel_metrics  # noqa: E402
from sc203_bplus.metrics import evaluate_predictions  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def case(seed, levels):
    g = np.random.default_rng(seed)
    n, h = 24, 64
    y = (np.arange(n) % 2).astype(np.int64)
    m = np.zeros((n, h, h), bool)
    for i in np.flatnonzero(y)[:-1]:                             # the last anomalous image has no mask
        for _ in range(g.integers(1, 4)):
            a, b, k = *g.integers(0, 50, 2), g.integers(1, 14)
            m[i, a:a + k, b:b + k] = True
    x = g.normal(size=m.shape) + 1.5 * m
    if levels:
        x = np.round(x * levels) / levels
    return y, m, x.max((1, 2)), torch.tensor(x, dtype=torch.float32)


@pytest.mark.parametrize("seed,levels", [(0, 0), (1, 0), (2, 2), (3, 20)])
def test_same_numbers_as_team_code(seed, levels):
    y, m, s, x = case(seed, levels)
    a, b = evaluate(y, m, s, x, DEV), evaluate_predictions(y, m, s, x, torch.device(DEV))
    assert a["n_anom_without_mask"] == 1
    for k, v in b.items():
        assert a[k] == v if v is None or isinstance(v, int) else abs(a[k] - v) < 1e-9, k
    ok = ~((y == 1) & ~m.any((1, 2)))
    assert abs(a["pixel_f1max"] - f1max(torch.tensor(m[ok]).reshape(-1), x[torch.tensor(ok)].reshape(-1))) < 1e-12


@pytest.mark.parametrize("block", [1, 7, 1000])
def test_block_size_does_not_matter(block):
    g = np.random.default_rng(5)
    m = np.zeros((3, 12, 12), bool)
    m[0, 2:5, 2:5] = m[1, 8:, 1:3] = True
    x = torch.tensor(np.round(g.normal(size=m.shape) * 3 + 2 * m) / 3, dtype=torch.float32)
    a, b = pixel_metrics(m, x, DEV, block), pixel_metrics(m, x, DEV)
    assert all(a[k] == b[k] or abs(a[k] - b[k]) < 1e-12 for k in a)
