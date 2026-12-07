"""Split adjustment.

Convention: prices are adjusted *backwards* to the most recent share basis, i.e. every price
before a split's ex-date is divided by the split ratio and volume multiplied by it. Returns are
then continuous across the split. Applying the table is causal for returns (ratios only rescale);
the table itself is metadata known on the ex-date.

Dividends are NOT price-adjusted, on purpose: the feed is not dividend-adjusted (validated), and dividends enter
position returns as cash via `dividends.py` (entitlement: entry_session < ex_session <= exit_session). Intraday labels
never span an overnight and are unaffected. The overnight-gap feature is still biased by the dividend on ex-dates.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import polars as pl

from . import config


@dataclass(frozen=True)
class Split:
    symbol: str
    ex_date: dt.date
    ratio: float  # new shares per old share (10 for a 10-for-1)
    source: str


SPLITS: tuple[Split, ...] = (
    Split("WMT", dt.date(2024, 2, 26), 3.0, "Walmart 3-for-1 split; confirmed by 1/3 overnight gap in data"),
    Split("NVDA", dt.date(2024, 6, 10), 10.0, "NVIDIA 10-for-1 split; confirmed by 1/10 overnight gap in data"),
    # Detected in the data (exact 1/2 overnight gaps) and matched to State Street's 2025-11-20 announcement of
    # 2-for-1 splits for five Select Sector SPDR ETFs (record 12/02, payable 12/04, split-adjusted trading 12/05):
    # https://www.businesswire.com/news/home/20251120957218/en/ (found via search; the page itself was not fetched).
    # Independently confirmed 2026-12-07: Yahoo Finance split events list exactly these 7 splits (and no others) for the 30 symbols.
    Split("XLB", dt.date(2025, 12, 5), 2.0, "State Street 2025-11-20 announcement; 1/2 gap in data"),
    Split("XLE", dt.date(2025, 12, 5), 2.0, "State Street 2025-11-20 announcement; 1/2 gap in data"),
    Split("XLK", dt.date(2025, 12, 5), 2.0, "State Street 2025-11-20 announcement; 1/2 gap in data"),
    Split("XLU", dt.date(2025, 12, 5), 2.0, "State Street 2025-11-20 announcement; 1/2 gap in data"),
    Split("XLY", dt.date(2025, 12, 5), 2.0, "State Street 2025-11-20 announcement; 1/2 gap in data"),
)


def adjustment_factor_expr(splits=SPLITS, date_col: str = "date") -> pl.Expr:
    """Cumulative divisor for prices on `date` = product of ratios of splits with ex_date > date."""
    f = pl.lit(1.0)
    for s in splits:
        f = f * pl.when((pl.col("symbol") == s.symbol) & (pl.col(date_col) < s.ex_date)).then(s.ratio).otherwise(1.0)
    return f


def adjust_splits(df: pl.DataFrame, splits=SPLITS) -> pl.DataFrame:
    """df needs columns symbol, ts_utc, open, high, low, close, volume."""
    d = df.with_columns(pl.col("ts_utc").dt.convert_time_zone(config.TZ).dt.date().alias("_date"))
    d = d.with_columns(adjustment_factor_expr(splits, "_date").alias("_f"))
    return d.with_columns(
        *[(pl.col(c) / pl.col("_f")).alias(c) for c in ("open", "high", "low", "close")],
        (pl.col("volume").cast(pl.Float64) * pl.col("_f")).alias("volume"),
    ).drop("_date", "_f")


def unexplained_gaps(daily_first_open_last_close: pl.DataFrame, threshold: float = 0.25) -> pl.DataFrame:
    """Guard: overnight |log gap| > threshold after adjustment suggests a missing corporate action.

    Input columns: symbol, date, first_open, last_close (already adjusted), sorted by date.
    """
    d = daily_first_open_last_close.sort("symbol", "date").with_columns(
        (pl.col("first_open") / pl.col("last_close").shift(1).over("symbol")).log().alias("log_gap")
    )
    return d.filter(pl.col("log_gap").abs() > threshold)
