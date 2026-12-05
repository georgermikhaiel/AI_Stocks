"""Dense minute panel: arrays of shape (S sessions, M=390 minute slots, A assets).

Timing convention (enforced throughout the project)
---------------------------------------------------
Databento OHLCV bars are stamped with the bar START. Slot m of a session holds the bar that
starts at 09:30 + m minutes and is complete (knowable) at 09:30 + m + 1.
A *decision at slot k* is made at time 09:30 + k + 1 and may use slots 0..k only.

Missing data
------------
A slot with no bar (no trade on the included venues) is NaN in open/high/low/close and 0 volume,
with observed=False. Slots at or after an early close are outside the session (in_session=False).
Bars outside the regular session are dropped. Duplicate (symbol, ts) rows raise.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import polars as pl

from . import config
from .calendar import Session


@dataclass
class Panel:
    dates: list[dt.date]
    symbols: list[str]
    n_bars: np.ndarray  # (S,) regular bars per session
    open: np.ndarray  # (S, M, A) float64, NaN if unobserved
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray  # (S, M, A) float64, 0 if unobserved
    observed: np.ndarray  # (S, M, A) bool
    in_session: np.ndarray  # (S, M) bool

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.close.shape

    def subset(self, session_idx) -> "Panel":
        """Contiguous sessions only: features treat index s-1 as the previous trading session."""
        i = np.asarray(session_idx)
        if len(i) > 1 and not np.all(np.diff(i) == 1):
            raise ValueError("Panel.subset requires contiguous, increasing session indices")
        return Panel(
            [self.dates[j] for j in i], list(self.symbols), self.n_bars[i],
            self.open[i], self.high[i], self.low[i], self.close[i], self.volume[i],
            self.observed[i], self.in_session[i],
        )


def build_panel(df: pl.DataFrame, sessions: list[Session], symbols: list[str]) -> Panel:
    """df: long frame with ts_utc (tz-aware UTC), symbol, open, high, low, close, volume.

    Rows whose New-York date is not in `sessions` are dropped (weekends/holidays/out-of-range).
    """
    M = config.FULL_SESSION_BARS
    S, A = len(sessions), len(symbols)
    date_index = {s.date: i for i, s in enumerate(sessions)}
    sym_index = {s: i for i, s in enumerate(symbols)}
    n_bars = np.array([s.n_bars for s in sessions], dtype=np.int64)

    tz = getattr(df.schema["ts_utc"], "time_zone", None)
    if tz != "UTC":
        raise ValueError(f"ts_utc must be a UTC-aware datetime, got time_zone={tz}")
    dup = df.height - df.unique(["symbol", "ts_utc"]).height
    if dup:
        raise ValueError(f"{dup} duplicate (symbol, ts_utc) rows")

    et = pl.col("ts_utc").dt.convert_time_zone(config.TZ)
    d = df.filter(pl.col("symbol").is_in(symbols)).with_columns(
        et.dt.date().alias("_date"),
        (et.dt.hour().cast(pl.Int32) * 60 + et.dt.minute().cast(pl.Int32) - config.RTH_OPEN_MIN).alias("_m"),
        (et.dt.second().cast(pl.Int32) + et.dt.nanosecond().cast(pl.Int32)).alias("_subminute"),
    )
    if d.filter(pl.col("_subminute") != 0).height:
        raise ValueError("timestamps not aligned to whole minutes")
    d = d.filter(pl.col("_date").is_in(list(date_index)))
    s_idx = d["_date"].replace_strict(date_index, return_dtype=pl.Int64).to_numpy()
    m_idx = d["_m"].to_numpy().astype(np.int64)
    keep = (m_idx >= 0) & (m_idx < n_bars[s_idx])  # regular session only, honouring early closes
    s_idx, m_idx = s_idx[keep], m_idx[keep]
    a_idx = d["symbol"].replace_strict(sym_index, return_dtype=pl.Int64).to_numpy()[keep]

    def dense(col: str, fill: float) -> np.ndarray:
        arr = np.full((S, M, A), fill, dtype=np.float64)
        arr[s_idx, m_idx, a_idx] = d[col].cast(pl.Float64).to_numpy()[keep]
        return arr

    observed = np.zeros((S, M, A), dtype=bool)
    observed[s_idx, m_idx, a_idx] = True
    in_session = np.arange(M)[None, :] < n_bars[:, None]
    return Panel(
        [s.date for s in sessions], list(symbols), n_bars,
        dense("open", np.nan), dense("high", np.nan), dense("low", np.nan), dense("close", np.nan),
        dense("volume", 0.0), observed, in_session,
    )


def ffill_close(p: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Forward-fill close within each session (never across sessions).

    Returns (close_ff, staleness) where staleness[s,k,a] = k - (last observed slot <= k),
    NaN before the first observed bar of the session. Causal by construction.
    """
    S, M, A = p.shape
    idx = np.where(p.observed, np.arange(M)[None, :, None], -1)
    last = np.maximum.accumulate(idx, axis=1)  # last observed slot index <= k, or -1
    has = last >= 0
    lc = np.where(has, last, 0)
    close_ff = np.take_along_axis(p.close, lc, axis=1)
    close_ff = np.where(has, close_ff, np.nan)
    stale = np.where(has, np.arange(M)[None, :, None] - last, np.nan).astype(np.float64)
    out_of_session = ~p.in_session[:, :, None]
    return np.where(out_of_session, np.nan, close_ff), np.where(out_of_session, np.nan, stale)
