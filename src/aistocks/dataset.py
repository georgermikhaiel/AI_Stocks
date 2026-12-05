"""Design matrix for cross-sectional experiments on a fixed intraday decision grid.

Decision grid: slots k = 14, 29, 44, ... (decisions at 09:45, 10:00, ... ET), k < n_bars - 1.
Rows = (session, grid slot, asset). Everything is computed from causal features (features.py),
forward labels (labels.py) and the macro calendar (known in advance).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import polars as pl

from . import config
from .features import compute_features
from .labels import forward_log_return
from .panel import Panel, ffill_close

GRID_FIRST, GRID_STEP = 14, 15
OWN = ("ret_1m", "ret_5m", "ret_15m", "ret_30m", "ret_60m", "ret_since_open", "gap", "prev_session_ret",
       "rv_15m", "rv_60m", "relvol_15m", "staleness", "minutes_since_open", "minutes_to_close")
CS_DEMEAN = ("ret_5m", "ret_30m", "ret_60m", "ret_since_open", "gap", "rv_60m", "relvol_15m")
MARKET = (("SPY", "ret_5m"), ("SPY", "ret_30m"), ("SPY", "ret_since_open"), ("SPY", "gap"), ("SPY", "rv_60m"),
          ("QQQ", "ret_30m"))


def grid_slots(M: int = config.FULL_SESSION_BARS) -> np.ndarray:
    return np.arange(GRID_FIRST, M - 1, GRID_STEP)


@dataclass
class Design:
    X: np.ndarray  # (N, F) float32
    names: list[str]
    s: np.ndarray  # (N,) session index
    k: np.ndarray  # (N,) decision slot
    a: np.ndarray  # (N,) asset index
    t: np.ndarray  # (N,) cross-section id = s * G + grid position
    labels: dict  # horizon -> (N,) forward log return
    dates: list[dt.date]
    symbols: list[str]


def event_flags(dates: list[dt.date], grid: np.ndarray, events: pl.DataFrame | None) -> dict[str, np.ndarray]:
    """(S, G) flags known at decision time: a CPI/NFP release happened at 08:30 today; FOMC statement
    today still pending (decision before 14:00) / already out."""
    S, G = len(dates), len(grid)
    out = {k: np.zeros((S, G), np.float32) for k in ("macro_release_today", "fomc_pending", "fomc_released")}
    if events is None:
        return out
    di = {d: i for i, d in enumerate(dates)}
    decision_min = config.RTH_OPEN_MIN + grid + 1
    for row in events.iter_rows(named=True):
        i = di.get(row["date"])
        if i is None:
            continue
        hh, mm = map(int, row["time_et"].split(":"))
        tmin = hh * 60 + mm
        if row["event"] in ("CPI", "NFP"):
            out["macro_release_today"][i] = 1.0  # 08:30 release precedes every decision
        elif row["event"] == "FOMC":
            out["fomc_pending"][i] = (decision_min < tmin).astype(np.float32)
            out["fomc_released"][i] = (decision_min >= tmin).astype(np.float32)
    return out


def load_events() -> pl.DataFrame | None:
    path = config.ROOT / "data/events/macro_events.csv"
    if not path.exists():
        return None
    return pl.read_csv(path, schema_overrides={"time_et": pl.Utf8}).with_columns(pl.col("date").str.to_date())


def build_design(p: Panel, horizons=(15, 30, 60, 120, "close"), events: pl.DataFrame | None = None) -> Design:
    S, M, A = p.shape
    grid = grid_slots(M)
    G = len(grid)
    f = compute_features(p)
    cols, names = [], []
    for n in OWN:
        cols.append(f[n][:, grid, :]); names.append(n)
    for n in CS_DEMEAN:
        v = f[n][:, grid, :]
        with np.errstate(all="ignore"):
            cols.append(v - np.nanmean(v, axis=2, keepdims=True))
        names.append(f"cs_{n}")
    for sym, n in MARKET:
        j = p.symbols.index(sym)
        cols.append(np.broadcast_to(f[n][:, grid, j : j + 1], (S, G, A))); names.append(f"{sym}_{n}")
    for n, v in event_flags(p.dates, grid, events).items():
        cols.append(np.broadcast_to(v[:, :, None], (S, G, A))); names.append(n)

    X = np.stack(cols, axis=-1).astype(np.float32)  # (S, G, A, F)
    labels = {h: forward_log_return(p, h)[0][:, grid, :] for h in horizons}
    s_idx, g_idx, a_idx = np.meshgrid(np.arange(S), np.arange(G), np.arange(A), indexing="ij")
    k_idx = grid[g_idx]
    valid = p.in_session[s_idx, k_idx] & (k_idx < (p.n_bars[s_idx] - 1))
    sel = valid.ravel()
    return Design(
        X=X.reshape(-1, X.shape[-1])[sel], names=names, s=s_idx.ravel()[sel], k=k_idx.ravel()[sel],
        a=a_idx.ravel()[sel], t=(s_idx * G + g_idx).ravel()[sel],
        labels={h: v.ravel()[sel] for h, v in labels.items()}, dates=list(p.dates), symbols=list(p.symbols),
    )


def triple_barrier(p: Panel, h: int | str, rv60: np.ndarray, rt_cost: float, ref_asset: int | None,
                   vol_mult: float = 0.5, tol: int = 5) -> np.ndarray:
    """Buy/hold/sell class at every slot: +1 if the (market-relative) log path from entry first rises by b,
    -1 if it first falls by b, 0 if neither before exit. b = max(2*rt_cost, vol_mult * rv60 * sqrt(H/60)),
    H = horizon in minutes. Path points are closes of slots entry..exit-1 (forward-filled), entry at the
    open of the entry bar (labels.py convention). NaN where the label is unavailable.
    rv60: (S, M, A) realised 60-min volatility feature (causal, known at decision time).
    """
    S, M, A = p.shape
    lab, es, xs = forward_log_return(p, h, tol)
    cff, _ = ffill_close(p)
    logc = np.log(cff)
    entry_open = np.log(np.take_along_axis(p.open, np.maximum(es, 0), axis=1))
    out = np.full((S, M, A), np.nan)
    kk = np.arange(M)[None, :, None]
    H = (xs - (kk + 1)).astype(float) if h == "close" else np.full((S, M, A), float(h))
    with np.errstate(invalid="ignore"):
        b = np.maximum(2 * rt_cost, vol_mult * rv60 * np.sqrt(np.maximum(H, 1) / 60.0))
    state = np.zeros((S, M, A))
    valid = np.isfinite(lab) & np.isfinite(b)
    if ref_asset is not None:
        ref_ok = np.isfinite(np.take_along_axis(np.broadcast_to(logc[:, :, ref_asset : ref_asset + 1], (S, M, A)),
                                                np.clip(es - 1, 0, M - 1), axis=1))
        valid &= ref_ok & (es >= 1)
    max_len = int(np.nanmax(np.where(valid, xs - es, 0))) + 1
    for d in range(max_len):
        j = es + d  # path slot
        live = valid & (j < np.where(h == "close", xs + 1, xs)) & (state == 0)
        if not live.any():
            continue
        jj = np.clip(j, 0, M - 1)
        path = np.take_along_axis(logc, jj, axis=1) - entry_open
        if ref_asset is not None:
            # Reference (e.g. SPY) path on the SAME clock slots as the asset, anchored at the reference's
            # forward-filled close just before the asset's entry bar (approximates its price at entry).
            ref_logc = np.broadcast_to(logc[:, :, ref_asset : ref_asset + 1], (S, M, A))
            ref_anchor = np.take_along_axis(ref_logc, np.clip(es - 1, 0, M - 1), axis=1)
            path = path - (np.take_along_axis(ref_logc, jj, axis=1) - ref_anchor)
        state = np.where(live & (path >= b), 1.0, state)
        state = np.where(live & (path <= -b), -1.0, state)
    return np.where(valid, state, np.nan)
