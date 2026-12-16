"""Local subspaces (LocalSubspaceAD, arXiv 2611.32424): k-means on build tokens, one PCA per cluster (EV tau),
score = min_k ||x-mu_k||^2 - ||B_k^T (x-mu_k)||^2 over ALL clusters (no assignment at test)."""
from __future__ import annotations

import math

import numpy as np
import torch

DEV = torch.device("cuda")


def _sample(tok: np.ndarray, n_max: int, seed: int = 0) -> torch.Tensor:
    n, p, d = tok.shape
    rng = np.random.default_rng(seed)
    per = max(1, n_max // n)
    out = []
    for i in range(n):
        idx = np.sort(rng.choice(p, size=min(per, p), replace=False))
        out.append(torch.from_numpy(np.asarray(tok[i][idx], dtype=np.float32)))
    return torch.cat(out).to(DEV)


@torch.no_grad()
def kmeans(x: torch.Tensor, k: int, iters: int = 25, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device=x.device).manual_seed(seed)
    # k-means++ init
    c = x[torch.randint(len(x), (1,), generator=g, device=x.device)]
    d2 = torch.cdist(x, c).square().squeeze(1)
    for _ in range(1, k):
        i = torch.multinomial(d2 / d2.sum(), 1, generator=g)
        c = torch.cat([c, x[i]])
        d2 = torch.minimum(d2, (x - x[i]).square().sum(1))
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        cnt = torch.bincount(a, minlength=k).float()
        s = torch.zeros_like(c).index_add_(0, a, x)
        empty = cnt == 0
        c = torch.where(empty[:, None], c, s / cnt.clamp_min(1)[:, None])
    return c


@torch.no_grad()
def fit_local(tok: np.ndarray, k: int, tau: float = 0.99, n_kmeans: int = 200_000, chunk: int = 32768, min_size: int = 50, seed: int = 0) -> dict:
    """Returns dict(mu[K,D], bases list[D,r_k], ranks, counts, centers)."""
    d = tok.shape[-1]
    cent = kmeans(_sample(tok, n_kmeans, seed), k, seed=seed)
    s1 = torch.zeros(k, d, dtype=torch.float64, device=DEV)
    s2 = torch.zeros(k, d, d, dtype=torch.float64, device=DEV)
    cnt = torch.zeros(k, dtype=torch.float64, device=DEV)
    flat = tok.reshape(-1, d)
    for i in range(0, flat.shape[0], chunk):
        x = torch.from_numpy(np.asarray(flat[i:i + chunk], dtype=np.float32)).to(DEV)
        a = torch.cdist(x, cent).argmin(1)
        for j in a.unique().tolist():
            xj = x[a == j] - cent[j]  # center on the k-means center first: avoids E[xx^T]-mu mu^T cancellation (bug B5)
            s1[j] += xj.sum(0).double()
            s2[j] += (xj.T @ xj).double()
            cnt[j] += xj.shape[0]
    keep = cnt >= min_size
    mus, bases, ranks = [], [], []
    for j in torch.nonzero(keep).flatten().tolist():
        m = s1[j] / cnt[j]
        mu = m + cent[j].double()
        cov = s2[j] / cnt[j] - torch.outer(m, m)
        cov = 0.5 * (cov + cov.T)
        ev, evec = torch.linalg.eigh(cov)
        ev, evec = ev.flip(0).clamp_min(0), evec.flip(1)
        r = int(torch.searchsorted(torch.cumsum(ev, 0) / ev.sum().clamp_min(1e-12), torch.tensor(tau, dtype=ev.dtype, device=DEV)).item()) + 1
        r = max(1, min(r, d - 1, int(cnt[j].item()) - 1))
        mus.append(mu.float())
        bases.append(evec[:, :r].float().contiguous())
        ranks.append(r)
    return {"mu": torch.stack(mus), "bases": bases, "ranks": ranks, "counts": cnt[keep].cpu().numpy(), "centers": cent[keep]}


@torch.no_grad()
def score_local(tok: np.ndarray, model: dict, bs: int = 8) -> torch.Tensor:
    n, p, d = tok.shape
    side = int(round(math.sqrt(p)))
    out = []
    for i in range(0, n, bs):
        x = torch.from_numpy(np.ascontiguousarray(tok[i:i + bs])).to(DEV, torch.float32).reshape(-1, d)
        best = None
        for mu, b in zip(model["mu"], model["bases"]):
            z = x - mu
            r = z.square().sum(1) - (z @ b).square().sum(1)
            best = r if best is None else torch.minimum(best, r)
        out.append(best.clamp_min(0).reshape(-1, side, side))
    return torch.cat(out)


def model_bytes(model: dict, bytes_per: float = 2.0) -> int:
    d = model["mu"].shape[1]
    return int(sum((r + 1) * d * bytes_per for r in model["ranks"]))
