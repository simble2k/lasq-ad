"""Exact single-pass float64 online PCA and covariance accumulator.

Uses Chan's parallel batch update in float64 so that build-set mean, sample
covariance (/(N-1)), and PCA spectrum match two-pass ``lasq_ad.pca.fit_pca_spectrum``
and ``lasq_ad.pca.compute_build_cov_f64`` to ~1e-12 while keeping only O(D^2)
memory (~5 MB for D=768) regardless of the number of training images.
"""

from __future__ import annotations

import torch

from lasq_ad.pca import PCASpectrum


class OnlineCovAccumulator:
    """Exact single-pass float64 mean & scatter accumulator via Chan's parallel formula."""

    def __init__(self, dim: int, device: torch.device | None = None) -> None:
        self.dim = int(dim)
        self.device = device if device is not None else torch.device("cpu")
        self.n: int = 0
        self.mu = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        self.m2 = torch.zeros((self.dim, self.dim), dtype=torch.float64, device=self.device)

    def update(self, tokens: torch.Tensor) -> None:
        """Ingest a batch of tokens of shape ``(..., D)``."""
        if tokens.ndim < 2 or int(tokens.shape[-1]) != self.dim:
            raise ValueError(f"Expected trailing dim {self.dim}, got shape {tuple(tokens.shape)}")
        flat = tokens.reshape(-1, self.dim).to(device=self.device, dtype=torch.float64)
        m = int(flat.shape[0])
        if m == 0:
            return

        mu_b = flat.mean(dim=0)
        centered = flat - mu_b
        s_b = centered.T @ centered

        if self.n == 0:
            self.n = m
            self.mu = mu_b
            self.m2 = s_b
            return

        n_old = self.n
        n_new = n_old + m
        delta = mu_b - self.mu
        self.mu = self.mu + delta * (float(m) / float(n_new))
        scale = (float(n_old) * float(m)) / float(n_new)
        self.m2 = self.m2 + s_b + torch.outer(delta, delta) * scale
        self.n = n_new

    def finalize(self, *, ev_threshold: float = 0.99) -> tuple[PCASpectrum, torch.Tensor]:
        """Return ``(PCASpectrum, cov_f64_cpu)`` matching ``fit_pca_spectrum`` & ``compute_build_cov_f64``."""
        if self.n < 2:
            raise ValueError(f"PCA requires at least 2 tokens, got {self.n}")
        cov = self.m2 / float(self.n - 1)
        cov = 0.5 * (cov + cov.T)

        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp_min(0.0)
        evecs = evecs[:, order]

        total_var = evals.sum().clamp_min(1e-12)
        cum = torch.cumsum(evals, dim=0) / total_var
        k_top = (
            int(torch.searchsorted(cum, torch.tensor(float(ev_threshold), dtype=torch.float64, device=self.device)).item())
            + 1
        )
        k_top = min(max(1, k_top), self.dim)

        spectrum = PCASpectrum(
            mu=self.mu.float().cpu().contiguous(),
            evals=evals.cpu().contiguous(),
            evecs=evecs.float().cpu().contiguous(),
            k_top=k_top,
            dim=self.dim,
            n_tokens=self.n,
            ev_threshold=float(ev_threshold),
        )
        return spectrum, cov.cpu().contiguous()
