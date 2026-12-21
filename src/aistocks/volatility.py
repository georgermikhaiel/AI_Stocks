"""E03: regular-session realised variance from 5-minute returns, subsampled over the five 1-minute grid offsets,
plus HAR inputs and forecast targets (docs/experiments/E03_preregistration_DRAFT.md).

Price path of session s (n = n_bars[s] regular minutes, times t = 0..n minutes after 09:30):
  P(0)  open of the session's first observed bar (the opening print)
  P(t)  close of slot t-1, forward-filled within the session (bar t-1 completes at 09:30 + t); before the first
        observed bar the path stays at P(0)
For grid offset o in 0..4 the grid is t = o, o+5, ..., <= n. RV²_o is the sum of squared log-price changes on that grid,
and RV² = mean over o of RV²_o. RV² is not rescaled for session length (an early-close indicator is a model input).

Missing (NaN) when fewer than MIN_INTERVAL_FRAC of the session's 5-minute intervals [5k, 5k+5) contain a trade, or when
the first print is later than OPEN_TOL minutes after 09:30 (same tolerance as an opening fill in daily.py).

Causality: RV² of session s uses only regular-session bars of session s. HAR terms at decision d use RV² of sessions <= d;
targets use sessions d+1 .. d+H only.
"""
from __future__ import annotations

import numpy as np

from .daily import OPEN_TOL
from .features import first_open
from .panel import Panel, ffill_close

GRID = 5
MIN_INTERVAL_FRAC = 0.8
HAR_WINDOWS = ((1, 1), (5, 4), (22, 18))  # (window, minimum finite sessions)


def price_path(p: Panel) -> np.ndarray:
    """(S, M+1, A) log price at t = 0..M minutes after 09:30; NaN beyond each session's close or with no prints."""
    S, M, A = p.shape
    cff, _ = ffill_close(p)
    fo, _ = first_open(p)
    path = np.empty((S, M + 1, A))
    path[:, 0, :] = fo
    path[:, 1:, :] = np.where(np.isnan(cff), fo[:, None, :], cff)  # before the first print: stay at the opening print
    t = np.arange(M + 1)[None, :]
    path = np.where((t <= p.n_bars[:, None])[:, :, None], path, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(path)


def interval_coverage(p: Panel) -> np.ndarray:
    """(S, A) fraction of the session's 5-minute intervals [5k, 5k+5) that contain at least one observed bar."""
    S, M, A = p.shape
    k = M // GRID
    has = p.observed[:, : k * GRID, :].reshape(S, k, GRID, A).any(axis=2)  # (S, k, A)
    n_int = p.n_bars // GRID
    in_sess = np.arange(k)[None, :] < n_int[:, None]
    return (has & in_sess[:, :, None]).sum(axis=1) / n_int[:, None]


def realised_variance(p: Panel) -> np.ndarray:
    """(S, A) subsampled 5-minute realised variance of the regular session (see module docstring)."""
    S, M, A = p.shape
    if np.any(p.n_bars % GRID):
        raise ValueError("session lengths must be multiples of the 5-minute grid")
    lp = price_path(p)
    rv2 = np.zeros((S, A))
    for o in range(GRID):
        g = lp[:, o::GRID, :]  # NaN beyond the close
        r = np.diff(g, axis=1)
        rv2 += np.nansum(r ** 2, axis=1)
    rv2 /= GRID
    _, fo_slot = first_open(p)
    ok = (interval_coverage(p) >= MIN_INTERVAL_FRAC) & (fo_slot <= OPEN_TOL)
    return np.where(ok, rv2, np.nan)


def har_terms(rv2: np.ndarray) -> dict[str, np.ndarray]:
    """Log HAR inputs at decision d: log of the mean RV² over sessions d-L+1..d (mean over finite sessions, NaN if
    fewer than the minimum are finite or the window starts before the sample)."""
    S, A = rv2.shape
    out = {}
    for L, need in HAR_WINDOWS:
        x = np.full((S, A), np.nan)
        for d in range(L - 1, S):
            w = rv2[d - L + 1: d + 1]
            n = np.isfinite(w).sum(axis=0)
            m = np.nansum(w, axis=0) / np.maximum(n, 1)
            x[d] = np.where(n >= need, m, np.nan)
        with np.errstate(divide="ignore"):
            out[f"har_{L}"] = np.log(x)
    return out


def target_variance(rv2: np.ndarray, H: int) -> np.ndarray:
    """(S, A) realised target variance for decision d: mean RV² over sessions d+1..d+H; NaN unless all are finite."""
    S, A = rv2.shape
    out = np.full((S, A), np.nan)
    for d in range(S - H):
        out[d] = rv2[d + 1: d + 1 + H].mean(axis=0)  # NaN propagates
    return out
