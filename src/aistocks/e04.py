"""E04: does ridge beat HAR once HAR knows the event calendar? See docs/experiments/E04_preregistration*.md.

`harx` = pooled log-HAR + event dummies (own earnings, CPI/NFP, FOMC, early close) for the forecast window, smeared.
`harx_asset` = per-asset intercept and HAR slopes, event coefficients shared across assets.
Every event input at decision d refers to sessions d+1 .. d+H and comes from the published calendar.
"""
from __future__ import annotations

import numpy as np

from .e03 import VolData, _ols, _ols_pred, smear

EVENTS = ("earnings", "macro", "fomc", "early_close")


def event_next_flags(v: VolData) -> dict[str, np.ndarray]:
    """(S, A) flags for session d+1 at decision d."""
    S, A = v.shape
    early = np.zeros(S)
    early[:-1] = v.early_close[1:].astype(float)
    earn = np.zeros((S, A)) if v.earnings_next is None else np.asarray(v.earnings_next, float)
    return {"earnings": earn, "macro": np.repeat(np.asarray(v.macro_next, float)[:, None], A, 1),
            "fomc": np.repeat(np.asarray(v.fomc_next, float)[:, None], A, 1),
            "early_close": np.repeat(early[:, None], A, 1)}


def event_inputs(v: VolData, H: int = 1, earnings_shift: int = 0) -> np.ndarray:
    """(N, 4) event counts over sessions d+1 .. d+H (H = 1: 0/1 flags). Sessions beyond the sample count as no event.

    earnings_shift = k moves every earnings flag k sessions later (k > 0) or |k| sessions earlier (k < 0); shift controls:
    the input then names the wrong day."""
    f = event_next_flags(v)
    k = earnings_shift
    if k:
        e = np.zeros_like(f["earnings"])
        if k > 0:
            e[k:] = f["earnings"][:-k]
        else:
            e[:k] = f["earnings"][-k:]
        f["earnings"] = e
    cols = []
    for k in EVENTS:
        x = f[k]
        acc = np.zeros_like(x)
        for j in range(H):  # flag at row d+j refers to session d+j+1
            acc[: x.shape[0] - j] += x[j:]
        cols.append(acc.ravel())
    return np.column_stack(cols)


def fit_harx(H3, E, y, fit, test):
    """Pooled OLS of y on [HAR terms, events]; returns ((N,) variance forecasts on test rows, coefficient dict)."""
    X = np.column_stack([H3, E])
    ok = np.isfinite(X).all(axis=1)
    f, t = fit & ok & np.isfinite(y), test & ok
    beta, sm = _ols(X[f], y[f])
    F = np.full(len(y), np.nan)
    F[t] = np.exp(_ols_pred(beta, X[t])) * sm
    return F, {"intercept": float(beta[0]), **{f"har{i}": float(b) for i, b in enumerate(beta[1:4])},
               **{k: float(b) for k, b in zip(EVENTS, beta[4:])}, "smear": sm}


def fit_harx_asset(H3, E, y, a, fit, test, n_assets):
    """OLS with asset-specific intercept and HAR slopes and shared event coefficients."""
    ok = np.isfinite(H3).all(axis=1) & np.isfinite(E).all(axis=1)
    f, t = fit & ok & np.isfinite(y), test & ok
    present = np.unique(a[f])

    def design(rows):
        Z = np.zeros((rows.sum(), 4 * len(present) + E.shape[1]))
        ar = a[rows]
        for j, g in enumerate(present):
            m = ar == g
            Z[m, 4 * j] = 1.0
            Z[m, 4 * j + 1: 4 * j + 4] = H3[rows][m]
        Z[:, 4 * len(present):] = E[rows]
        return Z

    Zf = design(f)
    beta, *_ = np.linalg.lstsq(Zf, y[f], rcond=None)
    sm = smear(y[f] - Zf @ beta)
    t = t & np.isin(a, present)
    F = np.full(len(y), np.nan)
    F[t] = np.exp(design(t) @ beta) * sm
    return F, {k: float(b) for k, b in zip(EVENTS, beta[4 * len(present):])}
