"""Forward-return labels with a realistic entry.

A decision at slot k (made at 09:30+k+1, see panel.py) cannot trade at the close of bar k.
Entry: the open of the first observed bar at slot e >= k+1, provided e - (k+1) <= `tol`.
Exit (fixed h): the price as of clock time e+h, measured from the ACTUAL entry so every label
spans exactly h minutes: the open of bar e+h if it traded, else the last trade before it
(forward-filled close of bar e+h-1). Requires e+h <= n_bars-1 (exit inside the session).
`h="close"`: exit at the forward-filled close of the session's last regular bar.
Labels never cross a session boundary. Unavailable -> NaN.
"""
from __future__ import annotations

import numpy as np

from .panel import Panel, ffill_close


def next_observed_slot(p: Panel) -> np.ndarray:
    """nxt[s, j, a] = smallest observed slot >= j (M if none). Shape (S, M+1, A); nxt[:, M] = M."""
    S, M, A = p.shape
    idx = np.where(p.observed, np.arange(M)[None, :, None], M)
    nxt = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]
    return np.concatenate([nxt, np.full((S, 1, A), M)], axis=1)


def _fill_at(p: Panel, nxt: np.ndarray, target: np.ndarray, tol: int) -> tuple[np.ndarray, np.ndarray]:
    """Open price and slot of the first observed bar at slot >= target (S, M, A) within tol, in session."""
    S, M, A = p.shape
    t = np.minimum(target, M)
    slot = np.take_along_axis(nxt, t, axis=1)
    ok = (target < M) & (slot < M) & (slot - target <= tol) & (slot < p.n_bars[:, None, None])
    px = np.take_along_axis(p.open, np.minimum(slot, M - 1), axis=1)
    return np.where(ok, px, np.nan), np.where(ok, slot, -1)


def forward_log_return(p: Panel, h: int | str, tol: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (label, entry_slot, exit_slot), each (S, M, A). Slots are -1 where unavailable."""
    S, M, A = p.shape
    nxt = next_observed_slot(p)
    k = np.broadcast_to(np.arange(M)[None, :, None], (S, M, A))
    entry_px, entry_slot = _fill_at(p, nxt, k + 1, tol)
    if h == "close":
        cff, _ = ffill_close(p)
        last = (p.n_bars - 1)[:, None, None]
        exit_px = np.broadcast_to(np.take_along_axis(cff, np.broadcast_to(last, (S, 1, A)), axis=1), (S, M, A))
        exit_slot = np.broadcast_to(last, (S, M, A)).copy()
        ok = (entry_slot >= 0) & (entry_slot <= last)
        exit_slot = np.where(ok, exit_slot, -1)
        label = np.where(ok, np.log(exit_px / entry_px), np.nan)
        return label, entry_slot, exit_slot
    if not isinstance(h, int) or h < 1:
        raise ValueError("h must be a positive int or 'close'")
    cff, _ = ffill_close(p)
    x = np.where(entry_slot >= 0, entry_slot + h, M)
    ok = (entry_slot >= 0) & (x <= (p.n_bars - 1)[:, None, None])
    xc = np.minimum(x, M - 1)
    open_x = np.take_along_axis(p.open, xc, axis=1)
    obs_x = np.take_along_axis(p.observed, xc, axis=1)
    prev_close = np.take_along_axis(cff, np.maximum(xc - 1, 0), axis=1)
    exit_px = np.where(obs_x, open_x, prev_close)
    ok &= np.isfinite(exit_px)
    return (np.where(ok, np.log(exit_px / entry_px), np.nan), np.where(ok, entry_slot, -1),
            np.where(ok, x, -1))
