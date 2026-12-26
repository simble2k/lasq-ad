"""CPU demo (~10 s): compress one synthetic class bank with every codec and compare.

    python examples/demo_synthetic.py

Synthetic 768-D patch features with a DINOv2-like spectrum stand in for real
DINOv2 tokens (real features need a GPU and the datasets). For each method and
budget it prints the bank size, the subspace error of the decoded bank, and how
well the anomaly map separates the synthetic defect from normal patches.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lasq_ad import compute_build_cov_f64, encode_bank, fit_pca_spectrum, load_bank  # noqa: E402
from lasq_ad.scoring import score_single_scale_tokens  # noqa: E402
from lasq_ad.synthetic import make_tokens  # noqa: E402

METHODS = ["PCA-FP16", "PCA-INT8", "Comp-INT8", "Comp-RTN4", "Comp-DCT2D-RTN4", "Comp-LDCT-RTN4", "Comp-LDCT-GPTQ4"]
BUDGETS = [None, 64.0, 16.0]


def separation(tokens: list[torch.Tensor], loaded: dict) -> float:
    """Mean score of defect patches / 99th percentile of normal patches (higher = easier to detect)."""
    ratios = []
    for tok, head, grid in zip(tokens, loaded["heads"], (4, 8)):
        s = score_single_scale_tokens(tok, head, torch.device("cpu")).reshape(tok.shape[0], -1)
        defect = torch.zeros(grid, grid, dtype=torch.bool)
        defect[:2, :2] = True
        d = defect.reshape(-1)
        ratios.append(float(s[:, d].mean() / torch.quantile(s[:, ~d].reshape(-1), 0.99)))
    return sum(ratios) / len(ratios)


def main() -> None:
    torch.manual_seed(0)
    build = make_tokens(768, n_images=50, grids=(4, 8), seed=1)
    test = make_tokens(768, n_images=20, grids=(4, 8), seed=2, anomaly_strength=3.0)
    t0 = time.perf_counter()
    spectra = [fit_pca_spectrum(t) for t in build]
    covs = [compute_build_cov_f64(t)[1] for t in build]
    print(f"PCA of {sum(t.shape[0] * t.shape[1] for t in build):,} build tokens (D=768, 2 scales): "
          f"{(time.perf_counter() - t0):.1f} s; PCA side keeps {[s.k_top for s in spectra]} columns, "
          f"complement {[s.k_minor for s in spectra]}\n")
    print(f"{'method':<18}{'budget':>8}{'KiB':>9}{'columns':>12}{'sin(max angle)':>16}{'defect/normal':>15}")
    for kib in BUDGETS:
        for method in METHODS:
            enc = encode_bank(spectra, method, budget_kib=kib, covs=covs)
            loaded = load_bank(enc["payload"], true_bases=enc["true_bases"])
            sin = max(d["sin_theta_max"] for d in loaded["diagnostics"])
            print(f"{method:<18}{'full' if kib is None else f'{kib:g}k':>8}{enc['raw_bytes'] / 1024:>9.1f}"
                  f"{str(enc['cols_per_scale']):>12}{sin:>16.3f}{separation(test, loaded):>15.2f}")
        print()
    print("Read: at a fixed byte budget the complement stores more useful directions than the PCA side,\n"
          "and INT4 needs a rotation (DCT) before rounding; GPTQ then lowers the covariance-weighted error.")


if __name__ == "__main__":
    main()
