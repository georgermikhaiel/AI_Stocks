"""Causal, generic market-state inputs. No technical-indicator library: only multi-scale log returns,
realised volatility, relative activity, opening gap, staleness and clock time.

Every feature at (session s, slot k) uses only slots 0..k of session s and earlier sessions
(see panel.py for the timing convention). Property-based tests perturb everything after (s, k)
and assert the features at (s, <=k) are unchanged.

The panel must contain consecutive trading sessions (it is built from the exchange calendar), so
"previous session" is simply index s-1.
"""
from __future__ import annotations

import numpy as np

from .panel import Panel, ffill_close

RET_LOOKBACKS = (1, 5, 15, 30, 60)
RV_WINDOWS = (15, 60)
VOL_WINDOWS = (15,)
VOLUME_BASELINE_SESSIONS = 5


def _lag(x: np.ndarray, L: int) -> np.ndarray:
    """x shifted forward by L slots within a session (NaN for k < L)."""
    out = np.full_like(x, np.nan)
    out[:, L:] = x[:, :-L]
    return out


def _rolling_sum(x: np.ndarray, L: int) -> np.ndarray:
    """Sum of x over slots k-L+1..k (NaN for k < L-1). x must be finite."""
    c = np.cumsum(x, axis=1)
    out = np.full_like(c, np.nan)
    out[:, L - 1] = c[:, L - 1]
    out[:, L:] = c[:, L:] - c[:, :-L]
    return out


def first_open(p: Panel) -> tuple[np.ndarray, np.ndarray]:
    """(S, A) open of the first observed bar of each session and its slot (M if none)."""
    S, M, A = p.shape
    slot = np.where(p.observed.any(axis=1), p.observed.argmax(axis=1), M)
    val = np.take_along_axis(p.open, np.minimum(slot, M - 1)[:, None, :], axis=1)[:, 0, :]
    return np.where(slot < M, val, np.nan), slot


def last_close(p: Panel, close_ff: np.ndarray) -> np.ndarray:
    """(S, A) forward-filled close at the last in-session slot."""
    return np.take_along_axis(close_ff, (p.n_bars - 1)[:, None, None].repeat(p.shape[2], 2), axis=1)[:, 0, :]


def compute_features(p: Panel) -> dict[str, np.ndarray]:
    S, M, A = p.shape
    cff, stale = ffill_close(p)
    feats: dict[str, np.ndarray] = {}
    logc = np.log(cff)

    for L in RET_LOOKBACKS:
        feats[f"ret_{L}m"] = logc - _lag(logc, L)

    fo, fo_slot = first_open(p)
    known_open = np.arange(M)[None, :, None] >= fo_slot[:, None, :]  # first bar of session has completed
    feats["ret_since_open"] = np.where(known_open, logc - np.log(fo)[:, None, :], np.nan)

    lc = last_close(p, cff)
    prev_lc = np.vstack([np.full((1, A), np.nan), lc[:-1]])
    prev_fo = np.vstack([np.full((1, A), np.nan), fo[:-1]])
    gap = np.log(fo / prev_lc)
    feats["gap"] = np.where(known_open, gap[:, None, :], np.nan)
    feats["prev_session_ret"] = np.broadcast_to(np.log(prev_lc / prev_fo)[:, None, :], (S, M, A)).copy()

    r1 = np.nan_to_num(logc - _lag(logc, 1), nan=0.0)
    for L in RV_WINDOWS:
        feats[f"rv_{L}m"] = np.sqrt(_rolling_sum(r1**2, L))

    # Relative activity: volume over the last L slots vs. the mean per-minute volume of the
    # previous VOLUME_BASELINE_SESSIONS sessions (strictly earlier sessions -> causal).
    per_min = p.volume.sum(axis=1) / p.n_bars[:, None]  # (S, A)
    B = VOLUME_BASELINE_SESSIONS
    base = np.full((S, A), np.nan)
    cs = np.vstack([np.zeros((1, A)), np.cumsum(per_min, axis=0)])
    base[B:] = (cs[B:S] - cs[0 : S - B]) / B
    for L in VOL_WINDOWS:
        vs = _rolling_sum(p.volume, L)
        feats[f"relvol_{L}m"] = np.log((vs + 1.0) / (L * base[:, None, :] + 1.0))

    feats["staleness"] = stale
    k1 = np.arange(1, M + 1, dtype=np.float64)[None, :]
    feats["minutes_since_open"] = np.broadcast_to(k1[:, :, None], (S, M, A)).copy()
    feats["minutes_to_close"] = np.broadcast_to((p.n_bars[:, None] - k1)[:, :, None], (S, M, A)).astype(np.float64)

    out_of_session = ~p.in_session[:, :, None]
    return {k: np.where(out_of_session, np.nan, v).astype(np.float32) for k, v in feats.items()}
