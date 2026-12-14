"""Stratified class-level paired inference (BCa CI, sign-flip p-value, Holm-Bonferroni).

Sources (bodies copied verbatim from sc203-subspace-compression @ 83e9a29):
  * ``stratified_class_level_inference``  sc203_bplus/stage8_mechanisms.py
  * ``holm_bonferroni_adjust``            sc203_bplus/runners/stage8_cross_family.py
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Any

import numpy as np


def stratified_class_level_inference(
    deltas_by_stratum: dict[str, dict[str, float]],
    *,
    stratum_weights: dict[str, float] | None = None,
    n_resamples: int = 10_000,
    tie_margin_pp: float = 0.50,
    seed: int = 20308,
) -> dict[str, Any]:
    """Stratified paired class-level BCa bootstrap, percentile CI, sign-flip permutation, and W/T/L.

    Preserves exact stratum weights (default equal-dataset macro: 0.5 MVTec + 0.5 VisA)
    across the point estimate, bootstrap resamples, stratified influence-function BCa
    acceleration, and stratified sign-flip permutation test.
    """
    strata = sorted(deltas_by_stratum.keys())
    if not strata:
        raise ValueError("deltas_by_stratum must be nonempty")
    if stratum_weights is None:
        weights = {s: 1.0 / float(len(strata)) for s in strata}
    else:
        w_sum = sum(float(stratum_weights[s]) for s in strata)
        weights = {s: float(stratum_weights[s]) / w_sum for s in strata}

    arrs = {s: np.asarray([float(v) for v in deltas_by_stratum[s].values()], dtype=np.float64) for s in strata}
    obs = sum(weights[s] * float(np.mean(arrs[s])) for s in strata)

    rng = np.random.default_rng(seed)
    boot = np.zeros(n_resamples, dtype=np.float64)
    flips = np.zeros(n_resamples, dtype=np.float64)
    for s in strata:
        d = arrs[s]
        n_s = d.size
        idx = rng.integers(0, n_s, size=(n_resamples, n_s))
        boot += weights[s] * d[idx].mean(axis=1)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, n_s))
        flips += weights[s] * (signs * d[None, :]).mean(axis=1)

    pct_lo = float(np.percentile(boot, 2.5))
    pct_hi = float(np.percentile(boot, 97.5))

    # Stratified empirical influence function for BCa acceleration
    psi_list = []
    loco_vals = []
    for s in strata:
        d = arrs[s]
        n_s = d.size
        mu_s = float(np.mean(d))
        psi_list.append(weights[s] * (d - mu_s) / float(n_s))
        if n_s > 1:
            for i in range(n_s):
                loo_s = (n_s * mu_s - d[i]) / float(n_s - 1)
                loco_vals.append(obs - weights[s] * mu_s + weights[s] * loo_s)
    psi = np.concatenate(psi_list)
    denom = float(np.sum(psi * psi))
    accel = 0.0 if denom <= 1e-24 else float(np.sum(psi**3) / (6.0 * (denom**1.5)))

    nd = NormalDist()
    prop_lt = float(np.mean(boot < obs))
    prop_lt = min(max(prop_lt, 0.5 / n_resamples), 1.0 - 0.5 / n_resamples)
    z0 = nd.inv_cdf(prop_lt)

    def _bca_q(z_alpha: float) -> float:
        num = z0 + z_alpha
        den = 1.0 - accel * num
        if abs(den) < 1e-12:
            return 0.025 if z_alpha < 0 else 0.975
        p = nd.cdf(z0 + num / den)
        return min(max(p, 0.0), 1.0)

    q_lo = _bca_q(nd.inv_cdf(0.025))
    q_hi = _bca_q(nd.inv_cdf(0.975))
    bca_lo = float(np.quantile(boot, q_lo))
    bca_hi = float(np.quantile(boot, q_hi))

    # Two-sided stratified sign-flip p-value: (1 + #{|T*| >= |T_obs|}) / (B + 1)
    p_signflip = float((1 + int(np.sum(np.abs(flips) >= abs(obs) - 1e-12))) / float(n_resamples + 1))

    # Win / Tie / Loss & worst/best class
    flat_pairs: list[tuple[str, float]] = []
    for s in strata:
        for cname, val in deltas_by_stratum[s].items():
            flat_pairs.append((f"{s}/{cname}", float(val)))
    wins = sum(1 for _, v in flat_pairs if v > tie_margin_pp)
    losses = sum(1 for _, v in flat_pairs if v < -tie_margin_pp)
    ties = len(flat_pairs) - wins - losses
    worst_cat, worst_val = min(flat_pairs, key=lambda kv: kv[1])
    best_cat, best_val = max(flat_pairs, key=lambda kv: kv[1])

    return {
        "obs_weighted_mean_pp": float(obs),
        "stratum_weights": weights,
        "percentile_ci95_low_pp": pct_lo,
        "percentile_ci95_high_pp": pct_hi,
        "bca_ci95_low_pp": bca_lo,
        "bca_ci95_high_pp": bca_hi,
        "bca_z0": float(z0),
        "bca_accel": float(accel),
        "signflip_p_two_sided": p_signflip,
        "loco_min_pp": float(min(loco_vals)) if loco_vals else float(obs),
        "loco_max_pp": float(max(loco_vals)) if loco_vals else float(obs),
        "wins_gt_margin": int(wins),
        "ties_within_margin": int(ties),
        "losses_lt_neg_margin": int(losses),
        "tie_margin_pp": float(tie_margin_pp),
        "worst_class": worst_cat,
        "worst_delta_pp": float(worst_val),
        "best_class": best_cat,
        "best_delta_pp": float(best_val),
        "n_classes_total": len(flat_pairs),
        "n_resamples": int(n_resamples),
    }


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Exact step-down Holm-Bonferroni adjusted p-values preserving key names."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj
