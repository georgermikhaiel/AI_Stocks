"""Synthetic-data helpers. Synthetic bars are generated in New York wall-clock time and converted to
UTC exactly as Databento delivers them, so DST and early closes are exercised."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from aistocks import calendar
from aistocks.panel import build_panel

NY = ZoneInfo("America/New_York")


def et_to_utc(d: dt.date, minute_of_day: int) -> dt.datetime:
    local = dt.datetime.combine(d, dt.time(minute_of_day // 60, minute_of_day % 60), tzinfo=NY)
    return local.astimezone(dt.UTC)


def synth_long(sessions, symbols, seed=0, drop_frac=0.0, extended_hours=True) -> pl.DataFrame:
    """Random-walk 1-min bars. Includes pre/post-market bars (07:00-09:29, close..19:59) when asked."""
    rng = np.random.default_rng(seed)
    rows = []
    px = {s: 100.0 * (1 + i) for i, s in enumerate(symbols)}
    for sess in sessions:
        minutes = list(range(9 * 60 + 30, sess.close_min))
        if extended_hours:
            minutes = list(range(7 * 60, 9 * 60 + 30)) + minutes + list(range(sess.close_min, 20 * 60))
        for m in minutes:
            for s in symbols:
                o = px[s]
                c = o * float(np.exp(rng.normal(0, 1e-3)))
                px[s] = c
                if rng.random() < drop_frac:
                    continue
                hi, lo = max(o, c) * 1.0002, min(o, c) * 0.9998
                rows.append((et_to_utc(sess.date, m), s, o, hi, lo, c, int(rng.integers(1, 5000))))
    return pl.DataFrame(
        rows, schema={"ts_utc": pl.Datetime("ns", "UTC"), "symbol": pl.Utf8, "open": pl.Float64,
                      "high": pl.Float64, "low": pl.Float64, "close": pl.Float64, "volume": pl.Int64},
        orient="row",
    )


@pytest.fixture(scope="session")
def dst_sessions():
    # 2024-03-10 is the US DST switch (Sunday): sessions straddle it.
    return calendar.sessions(dt.date(2024, 3, 4), dt.date(2024, 3, 13))


@pytest.fixture(scope="session")
def early_close_sessions():
    return calendar.sessions(dt.date(2024, 11, 20), dt.date(2024, 12, 3))  # 2024-11-29 closes 13:00


@pytest.fixture(scope="session")
def syms():
    return ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


@pytest.fixture(scope="session")
def panel_full(early_close_sessions, syms):
    return build_panel(synth_long(early_close_sessions, syms, seed=1), early_close_sessions, syms)


@pytest.fixture(scope="session")
def panel_gappy(early_close_sessions, syms):
    return build_panel(synth_long(early_close_sessions, syms, seed=2, drop_frac=0.3), early_close_sessions, syms)
