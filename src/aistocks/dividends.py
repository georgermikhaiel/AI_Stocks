"""Cash dividends as part of position returns.

Facts established before this module was written (docs/experiments/dividend_feed_validation.json):
the Databento feed is NOT dividend-adjusted (prices drop by the dividend at the ex-date open; slope 1.15 ± 0.10
over 380 ex-dates, placebos at ±1 session ≈ 0). Prices are only split-adjusted, by `corporate_actions.adjust_splits`.
So dividends are added as cash, exactly once, and prices are never dividend-adjusted (that would double-count).

Entitlement rule. A position is entitled to a dividend iff it is held across the start of the ex-date, i.e.
it was opened in a session strictly before the ex-date session and is still open at the ex-date open:

    entry_session < ex_session <= exit_session

  - Carried into the ex-date (opened on or before the previous session, any time of day, including its close):
    receives the dividend, even if closed at the ex-date open.
  - Opened at the ex-date open (or later that day): receives nothing.
  - Closed before the ex-date (at the previous close or earlier): receives nothing.
  - Shorts held across the ex-date owe the dividend. This follows automatically: the total return is computed per
    share and a short position earns −1 × that return.
  - Intraday positions (entry and exit in the same session) never span an ex-date: cash is always 0, so E01 is unchanged.

Amounts in `data/events/dividends.csv` are per share on the latest (split-adjusted) share basis, matching the
backward split-adjusted prices. The cash is added to the exit value without reinvestment:
    total simple return = (exit_px + cash) / entry_px − 1.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from . import config
from .io import HoldoutAccessError

DIVIDENDS_CSV = config.ROOT / "data/events/dividends.csv"


def load_dividends(path=DIVIDENDS_CSV) -> pl.DataFrame:
    """symbol, ex_date, amount_adj, ... Raises if any ex-date falls in the protected holdout period."""
    df = pl.read_csv(path).with_columns(pl.col("ex_date").str.to_date())
    if df.height and df["ex_date"].max() >= config.HOLDOUT_FIRST_SESSION:
        raise HoldoutAccessError(f"dividend table reaches {df['ex_date'].max()}, holdout starts {config.HOLDOUT_FIRST_SESSION}")
    if df.select(pl.struct("symbol", "ex_date").is_duplicated().any()).item():
        raise ValueError("duplicate (symbol, ex_date) rows in the dividend table")
    if (df["amount_adj"] <= 0).any():
        raise ValueError("non-positive dividend amount")
    return df


def dividend_matrix(dates: list[dt.date], symbols: list[str], df: pl.DataFrame, strict: bool = True) -> np.ndarray:
    """(S, A) cash per (split-adjusted) share on each ex-date session; 0 elsewhere.

    strict: an ex-date inside [dates[0], dates[-1]] that is not one of `dates` is an error (it would be silently lost).
    """
    di = {d: i for i, d in enumerate(dates)}
    ai = {s: i for i, s in enumerate(symbols)}
    D = np.zeros((len(dates), len(symbols)))
    for r in df.iter_rows(named=True):
        if r["symbol"] not in ai:
            continue
        s = di.get(r["ex_date"])
        if s is None:
            if strict and dates and dates[0] <= r["ex_date"] <= dates[-1]:
                raise ValueError(f"ex-date {r['ex_date']} for {r['symbol']} is not a session in the panel")
            continue
        D[s, ai[r["symbol"]]] += r["amount_adj"]
    return D


def entitled_cash(D: np.ndarray, entry_session: np.ndarray, exit_session: np.ndarray, asset: np.ndarray) -> np.ndarray:
    """Sum of D[t, asset] over entry_session < t <= exit_session (per share). Vectorised over positions."""
    entry_session, exit_session, asset = (np.asarray(x, dtype=np.int64) for x in (entry_session, exit_session, asset))
    if np.any(exit_session < entry_session):
        raise ValueError("exit before entry")
    C = np.vstack([np.zeros((1, D.shape[1])), np.cumsum(D, axis=0)])  # C[t] = sum of D[:t]
    return C[exit_session + 1, asset] - C[entry_session + 1, asset]


def total_simple_return(entry_px, exit_px, cash) -> np.ndarray:
    """Per-share return of a long position including entitled dividend cash. A short earns −1 × this."""
    return (np.asarray(exit_px, float) + np.asarray(cash, float)) / np.asarray(entry_px, float) - 1.0


def total_log_return(entry_px, exit_px, cash) -> np.ndarray:
    return np.log1p(total_simple_return(entry_px, exit_px, cash))
