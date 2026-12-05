"""Evaluation statistics that respect dependence between observations."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def rank_ic(pred: np.ndarray, target: np.ndarray, min_assets: int = 5) -> np.ndarray:
    """Cross-sectional Spearman correlation per row. pred/target: (T, A). NaN where too few pairs."""
    pred, target = np.asarray(pred, float), np.asarray(target, float)
    out = np.full(pred.shape[0], np.nan)
    for t in range(pred.shape[0]):
        m = np.isfinite(pred[t]) & np.isfinite(target[t])
        if m.sum() < min_assets:
            continue
        a, b = rankdata(pred[t, m]), rankdata(target[t, m])
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        out[t] = (a * b).sum() / den if den > 0 else np.nan
    return out


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One resample of 0..n-1 (Politis & Romano 1994): geometric block lengths, circular wrap."""
    if n < 1 or mean_block < 1:
        raise ValueError("need n >= 1 and mean_block >= 1")
    new_block = rng.random(n) < 1.0 / mean_block
    new_block[0] = True
    block_id = np.cumsum(new_block) - 1
    block_start_pos = np.flatnonzero(new_block)  # position in the output where each block starts
    block_origin = rng.integers(n, size=block_start_pos.size)  # where each block starts in the data
    offset = np.arange(n) - block_start_pos[block_id]
    return (block_origin[block_id] + offset) % n


def bootstrap_mean_ci(x: np.ndarray, mean_block: float = 10, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile CI for the mean of a dependent series (e.g. per-session mean IC). NaNs dropped first."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    means = np.array([x[stationary_bootstrap_indices(len(x), mean_block, rng)].mean() for _ in range(n_boot)])
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    r = np.asarray(returns, float)
    sd = r.std(ddof=1)
    # Floating-point noise makes the sd of a constant series ~1e-18 rather than 0; treat as undefined.
    if not np.isfinite(sd) or sd <= 1e-12 * max(1.0, float(np.abs(r).max(initial=0.0))):
        return float("nan")
    return float(r.mean() / sd * np.sqrt(periods_per_year))


def sharpe_se_iid(sr_annual: float, years: float, periods_per_year: float = 252) -> float:
    """Approximate SE of an annualised Sharpe estimate under IID normal returns (Lo 2002).

    Per-period: SE(SR_p) = sqrt((1 + SR_p^2 / 2) / T). Annualising with q periods/year, T = q*years:
    SE(SR_a) = sqrt(q) * SE(SR_p) = sqrt((1 + SR_a^2 / (2q)) / years).
    """
    if years <= 0:
        return float("nan")
    return float(np.sqrt((1 + sr_annual**2 / (2 * periods_per_year)) / years))
