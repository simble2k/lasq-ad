"""Exact float64 PCA of normal patch features and basis selection.

Source (copied verbatim, numerics unchanged):
  sc203_bplus/subspace_codec.py      PCASpectrum, fit_pca_spectrum, select_basis
  sc203_bplus/runners/stage7_v3_optim.py  compute_build_cov_f64
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

VALID_SIDES = ("top", "minor", "adaptive")
VALID_MINOR_STRATEGIES = ("contiguous", "strided")


@dataclass
class PCASpectrum:
    """Exact two-pass float64 PCA spectrum for one input scale.

    ``top`` = the k_top leading eigenvectors that explain ``ev_threshold`` of
    the variance (the PCA side); ``minor`` = the remaining D - k_top directions
    (the complement, "Comp" side).
    """

    mu: torch.Tensor        # (D,) float32 on CPU
    evals: torch.Tensor     # (D,) float64 descending >= 0 on CPU
    evecs: torch.Tensor     # (D, D) float32 columns ordered by evals descending on CPU
    k_top: int              # smallest k with cumulative variance >= ev_threshold
    dim: int
    n_tokens: int
    ev_threshold: float

    @property
    def k_minor(self) -> int:
        return self.dim - self.k_top

    @property
    def adaptive_side(self) -> str:
        # Tie -> "top" (locked rule)
        return "top" if self.k_top <= self.k_minor else "minor"

    @property
    def adaptive_rank(self) -> int:
        return min(self.k_top, self.k_minor)


def fit_pca_spectrum(
    tokens: torch.Tensor,
    *,
    device: torch.device | None = None,
    ev_threshold: float = 0.99,
    chunk_size: int = 16384,
) -> PCASpectrum:
    """Exact two-pass float64 mean & sample covariance PCA over all build tokens."""
    if tokens.ndim == 3:
        flat = tokens.reshape(-1, tokens.shape[-1])
    elif tokens.ndim == 2:
        flat = tokens
    else:
        raise ValueError(f"Expected 2D or 3D tokens, got shape {tuple(tokens.shape)}")
    total_tokens, dim = int(flat.shape[0]), int(flat.shape[1])
    if total_tokens < 2:
        raise ValueError("PCA requires at least 2 tokens")

    work_dev = device if device is not None else flat.device
    mu = torch.zeros(dim, dtype=torch.float64, device=work_dev)
    for start in range(0, total_tokens, chunk_size):
        chunk = flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64)
        mu += chunk.sum(dim=0)
    mu /= total_tokens

    cov = torch.zeros((dim, dim), dtype=torch.float64, device=work_dev)
    for start in range(0, total_tokens, chunk_size):
        centered = flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64) - mu
        cov += centered.T @ centered
    cov /= max(total_tokens - 1, 1)
    # Symmetrize numerically before eigh
    cov = 0.5 * (cov + cov.T)

    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]

    total_var = evals.sum().clamp_min(1e-12)
    cum = torch.cumsum(evals, dim=0) / total_var
    k_top = int(torch.searchsorted(cum, torch.tensor(ev_threshold, dtype=torch.float64, device=work_dev)).item()) + 1
    k_top = min(max(1, k_top), dim)

    return PCASpectrum(
        mu=mu.float().cpu().contiguous(),
        evals=evals.cpu().contiguous(),
        evecs=evecs.float().cpu().contiguous(),
        k_top=k_top,
        dim=dim,
        n_tokens=total_tokens,
        ev_threshold=float(ev_threshold),
    )


def make_spectrum_for_tau(spectrum: PCASpectrum, ev_threshold: float) -> PCASpectrum:
    """Recompute ``k_top`` for a new variance threshold ``tau`` without refitting PCA.

    Copied verbatim from ``sc203_bplus/stage8_mechanisms.py``.
    """
    evals = spectrum.evals.to(dtype=torch.float64)
    total_var = evals.sum().clamp_min(1e-12)
    cum = torch.cumsum(evals, dim=0) / total_var
    k_top = int(torch.searchsorted(cum, torch.tensor(float(ev_threshold), dtype=torch.float64)).item()) + 1
    k_top = min(max(1, k_top), spectrum.dim)
    return PCASpectrum(
        mu=spectrum.mu,
        evals=spectrum.evals,
        evecs=spectrum.evecs,
        k_top=k_top,
        dim=spectrum.dim,
        n_tokens=spectrum.n_tokens,
        ev_threshold=float(ev_threshold),
    )


def compute_build_cov_f64(
    tokens: torch.Tensor,
    *,
    device: torch.device | None = None,
    chunk_size: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact two-pass float64 mean and sample covariance (/(n-1)) from raw build tokens.

    This covariance is the GPTQ Hessian used by the ``*-GPTQ4`` methods.
    Returns (mu_f64, cov_f64) on CPU in torch.float64.
    """
    if tokens.ndim == 3:
        flat = tokens.reshape(-1, tokens.shape[-1])
    elif tokens.ndim == 2:
        flat = tokens
    else:
        raise ValueError(f"Expected 2D or 3D tokens, got shape {tuple(tokens.shape)}")
    total_tokens, dim = int(flat.shape[0]), int(flat.shape[1])
    if total_tokens < 2:
        raise ValueError("Covariance requires at least 2 tokens")

    work_dev = device if device is not None else flat.device
    mu = torch.zeros(dim, dtype=torch.float64, device=work_dev)
    for start in range(0, total_tokens, chunk_size):
        chunk = flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64)
        mu += chunk.sum(dim=0)
    mu /= float(total_tokens)

    cov = torch.zeros((dim, dim), dtype=torch.float64, device=work_dev)
    for start in range(0, total_tokens, chunk_size):
        centered = flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64) - mu
        cov += centered.T @ centered
    cov /= float(max(total_tokens - 1, 1))
    cov = 0.5 * (cov + cov.T)
    return mu.cpu().contiguous(), cov.cpu().contiguous()


def select_basis(
    spectrum: PCASpectrum,
    side_mode: str,
    *,
    max_cols: int | None = None,
    minor_strategy: str = "contiguous",
) -> tuple[str, torch.Tensor, int]:
    """Choose side BEFORE truncation, then select up to max_cols eigenvectors.

    Under a byte budget the complement keeps its *smallest-variance* directions
    (the tail of the spectrum), the PCA side keeps its leading directions.
    Returns (chosen_side, U_selected (D, m) float32 CPU, full_rank_of_chosen_side).
    """
    if side_mode == "top":
        chosen = "top"
    elif side_mode == "minor":
        chosen = "minor"
    elif side_mode == "adaptive":
        chosen = spectrum.adaptive_side
    else:
        raise ValueError(f"Invalid side_mode: {side_mode}")

    dim = spectrum.dim
    full_m = spectrum.k_top if chosen == "top" else spectrum.k_minor
    m = full_m if max_cols is None else min(full_m, max(0, int(max_cols)))
    if m == 0:
        return chosen, torch.zeros((dim, 0), dtype=torch.float32), full_m

    if chosen == "top":
        return chosen, spectrum.evecs[:, :m].contiguous(), full_m

    # chosen == "minor": complement indices are [k_top, dim - 1] (smallest eigenvalues at end)
    if minor_strategy == "contiguous":
        # Smallest m eigenvalues contiguous at the tail
        return chosen, spectrum.evecs[:, dim - m : dim].contiguous(), full_m
    if minor_strategy == "strided":
        if m == 1:
            idx = torch.tensor([dim - 1], dtype=torch.long)
        else:
            idx = torch.linspace(spectrum.k_top, dim - 1, m).round().long()
        return chosen, spectrum.evecs[:, idx].contiguous(), full_m
    raise ValueError(f"Invalid minor_strategy: {minor_strategy}")
