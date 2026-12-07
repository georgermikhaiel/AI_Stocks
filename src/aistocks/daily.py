"""Daily bars from the split-adjusted 1-minute panel, with dividend-aware returns (E02).

Timing (session d):
  open_d   first regular-session bar's open, only if that bar starts within OPEN_TOL minutes of 09:30, else NaN
           (an order at the open is assumed filled at the first print; a late first print is not an opening fill).
  close_d  close of the last regular-session slot (forward-filled within the session; staleness recorded).
A decision is taken after close_d using information up to close_d only. Positions enter at open_{d+1}.

Dividends (see dividends.py): the feed is not dividend-adjusted; cash is added exactly once using
entitled_cash (entry_session < ex_session <= exit_session):
  ret_1d       log((close_d + div_d) / close_{d-1})       holder carried from close_{d-1} is entitled on ex-date d
  overnight_d  log((open_d + div_d) / close_{d-1})        same holder, measured at the open
  intraday_d   log(close_d / open_d)                      opened at the ex-date open: not entitled
  label_H(d)   log((open_{d+1+H} + cash) / open_{d+1})    cash = div on sessions in (d+1, d+1+H]

Splits: prices are split-adjusted upstream (adjust_splits). Feed volume across splits is not trustworthy
(docs/experiments/split_feed_validation.json), so relative volume is NaN whenever its baseline window contains a
split ex-date of that asset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dividends import entitled_cash
from .features import first_open, last_close
from .panel import Panel, ffill_close

OPEN_TOL = 5  # minutes after 09:30 within which the first print counts as the opening fill
RELVOL_BASE = 20


@dataclass
class DailyBars:
    dates: list
    symbols: list
    open: np.ndarray  # (S, A)
    open_slot: np.ndarray  # (S, A) first observed slot (M if none)
    close: np.ndarray  # (S, A)
    close_stale_min: np.ndarray  # (S, A) minutes between the last observed bar and the session's last slot
    dollar_volume: np.ndarray  # (S, A)
    rv: np.ndarray  # (S, A) sqrt of the sum of squared 1-minute log returns within the session
    div: np.ndarray  # (S, A) dividend cash per (split-adjusted) share on ex-date sessions
    split_ex: np.ndarray  # (S, A) bool: session is a split ex-date for the asset

    @property
    def shape(self):
        return self.close.shape


def build_daily(p: Panel, div: np.ndarray, split_ex: np.ndarray) -> DailyBars:
    S, M, A = p.shape
    if div.shape != (S, A) or split_ex.shape != (S, A):
        raise ValueError("div and split_ex must be (S, A)")
    cff, _ = ffill_close(p)
    fo, fo_slot = first_open(p)
    opn = np.where(fo_slot <= OPEN_TOL, fo, np.nan)
    cls = last_close(p, cff)
    last_obs = np.where(p.observed.any(axis=1), M - 1 - p.observed[:, ::-1, :].argmax(axis=1), -1)
    stale = np.where(last_obs >= 0, (p.n_bars[:, None] - 1) - last_obs, np.nan).astype(float)
    logc = np.log(cff)
    r1 = np.diff(logc, axis=1)
    r1 = np.where(np.isfinite(r1), r1, 0.0)
    rv = np.sqrt((r1 ** 2).sum(axis=1))
    rv = np.where(p.observed.any(axis=1), rv, np.nan)
    dv = np.nansum(np.where(p.observed, p.close * p.volume, 0.0), axis=1)
    return DailyBars(list(p.dates), list(p.symbols), opn, fo_slot, cls, stale, dv, rv, div.astype(float), split_ex.astype(bool))


def _lagged(x: np.ndarray, L: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=float)
    out[L:] = x[:-L]
    return out


def _rolling_sum(x: np.ndarray, L: int) -> np.ndarray:
    """Sum over sessions d-L+1..d (NaN if any missing or d < L-1)."""
    out = np.full_like(x, np.nan, dtype=float)
    for d in range(L - 1, x.shape[0]):
        out[d] = x[d - L + 1: d + 1].sum(axis=0)
    return out


def daily_returns(b: DailyBars) -> dict[str, np.ndarray]:
    prev_close = _lagged(b.close, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "ret_1d": np.log((b.close + b.div) / prev_close),
            "overnight": np.log((b.open + b.div) / prev_close),
            "intraday": np.log(b.close / b.open),
        }


def daily_features(b: DailyBars) -> dict[str, np.ndarray]:
    """Own features at decision d (after close_d). Every value uses sessions <= d only."""
    r = daily_returns(b)
    f = {"ret_1d": r["ret_1d"], "ret_5d": _rolling_sum(r["ret_1d"], 5), "ret_20d": _rolling_sum(r["ret_1d"], 20),
         "overnight": r["overnight"], "intraday": r["intraday"]}
    var = b.rv ** 2
    f["rv_5d"] = np.sqrt(_rolling_sum(var, 5) / 5)
    f["rv_20d"] = np.sqrt(_rolling_sum(var, 20) / 20)
    base = _lagged(_rolling_sum(b.dollar_volume, RELVOL_BASE) / RELVOL_BASE, 1)  # sessions d-20..d-1
    split_in_window = _rolling_sum(b.split_ex.astype(float), RELVOL_BASE + 1) > 0  # split ex-date in d-20..d
    split_in_window = np.where(np.isnan(_rolling_sum(b.split_ex.astype(float), RELVOL_BASE + 1)), False, split_in_window)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.log((b.dollar_volume + 1.0) / (base + 1.0))
    f["relvol"] = np.where(split_in_window, np.nan, rel)
    return f


def forward_label(b: DailyBars, H: int) -> np.ndarray:
    """(S, A) log total return from open_{d+1} to open_{d+1+H}, with entitled dividend cash. NaN if unavailable."""
    S, A = b.shape
    out = np.full((S, A), np.nan)
    d = np.arange(S - 1 - H)
    if len(d) == 0:
        return out
    e, x = d + 1, d + 1 + H
    for a in range(A):
        cash = entitled_cash(b.div, e, x, np.full(len(d), a))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[d, a] = np.log((b.open[x, a] + cash) / b.open[e, a])
    return out


def open_to_open_simple(b: DailyBars) -> np.ndarray:
    """(S, A) simple total return of holding from open_{d+1} to open_{d+2} (period indexed by decision d)."""
    return np.expm1(forward_label(b, 1))
