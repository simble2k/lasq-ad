import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.compare import holm, paired


def test_holm_matches_hand_calculation():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_verdicts():
    r = np.random.default_rng(0)
    assert paired(r.normal(3, 1, 30), 0.5)[-1] == "better"
    assert paired(r.normal(-3, 1, 30), 0.5)[-1] == "worse"
    assert paired(r.normal(0, 0.1, 30), 0.5)[-1] == "equivalent"
    assert paired(r.normal(0, 5, 30), 0.5)[-1] == "inconclusive"
