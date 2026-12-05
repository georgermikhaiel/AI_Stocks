import datetime as dt

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from aistocks import calendar
from aistocks.corporate_actions import Split, adjust_splits, unexplained_gaps
from conftest import et_to_utc


def test_calendar_known_facts():
    s = {x.date: x.n_bars for x in calendar.sessions(dt.date(2024, 7, 1), dt.date(2024, 12, 31))}
    assert s[dt.date(2024, 7, 3)] == 210  # 13:00 early close
    assert s[dt.date(2024, 11, 29)] == 210
    assert s[dt.date(2024, 12, 24)] == 210
    assert dt.date(2024, 7, 4) not in s and dt.date(2024, 12, 25) not in s
    assert s[dt.date(2024, 7, 5)] == 390


def test_calendar_matches_independent_session_count_of_dev_period():
    # 819 = number of dates with SPY regular-session bars, computed from the data by verify_and_split.py
    assert len(calendar.sessions(dt.date(2023, 4, 3), dt.date(2026, 7, 9))) == 819


def _frame(rows):
    return pl.DataFrame(rows, schema={"ts_utc": pl.Datetime("ns", "UTC"), "symbol": pl.Utf8, "open": pl.Float64,
                                      "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
                                      "volume": pl.Int64}, orient="row")


def test_split_oracle_and_timezone_boundary():
    ex = dt.date(2024, 6, 10)
    sp = (Split("NVDA", ex, 10.0, "test"),)
    rows = [
        (et_to_utc(dt.date(2024, 6, 7), 15 * 60 + 59), "NVDA", 1200.0, 1210.0, 1190.0, 1200.0, 100),
        # 20:30 ET on 6/9 is 00:30 UTC on 6/10: must still count as BEFORE the ex-date (NY date)
        (et_to_utc(dt.date(2024, 6, 9), 20 * 60 + 30), "NVDA", 1205.0, 1205.0, 1205.0, 1205.0, 5),
        (et_to_utc(dt.date(2024, 6, 10), 9 * 60 + 30), "NVDA", 121.0, 122.0, 120.0, 121.0, 1000),
        (et_to_utc(dt.date(2024, 6, 7), 15 * 60 + 59), "SPY", 530.0, 531.0, 529.0, 530.0, 50),
    ]
    out = adjust_splits(_frame(rows), sp).sort("symbol", "ts_utc")
    nv = out.filter(pl.col("symbol") == "NVDA")
    np.testing.assert_allclose(nv["close"].to_numpy(), [120.0, 120.5, 121.0])
    np.testing.assert_allclose(nv["high"].to_numpy(), [121.0, 120.5, 122.0])
    np.testing.assert_allclose(nv["volume"].to_numpy(), [1000.0, 50.0, 1000.0])
    spy = out.filter(pl.col("symbol") == "SPY")
    assert spy["close"].item() == 530.0 and spy["volume"].item() == 50.0


@settings(max_examples=40, deadline=None)
@given(ratio=st.sampled_from([2.0, 3.0, 4.0, 10.0, 0.5]), day=st.integers(1, 4))
def test_split_metamorphic_roundtrip(ratio, day):
    """Imposing an artificial split on a continuous series and then adjusting recovers the series."""
    dates = [dt.date(2024, 5, d) for d in (6, 7, 8, 9, 10)]
    rows = [(et_to_utc(d, 600), "X", 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 1000) for i, d in enumerate(dates)]
    base = _frame(rows)
    ex = dates[day]
    et_date = pl.col("ts_utc").dt.convert_time_zone("America/New_York").dt.date()
    split_raw = base.with_columns(
        *[pl.when(et_date >= ex).then(pl.col(c) / ratio).otherwise(pl.col(c)).alias(c) for c in ("open", "high", "low", "close")],
        pl.when(et_date >= ex).then(pl.col("volume") * ratio).otherwise(pl.col("volume")).cast(pl.Float64).alias("volume"),
    )
    adj = adjust_splits(split_raw, (Split("X", ex, ratio, "t"),))
    # Adjusted == original divided by ratio everywhere (most-recent-share basis)
    np.testing.assert_allclose(adj["close"].to_numpy(), base["close"].to_numpy() / ratio)
    np.testing.assert_allclose(adj["volume"].to_numpy(), base["volume"].to_numpy() * ratio)
    r_adj = np.diff(np.log(adj["close"].to_numpy()))
    r_orig = np.diff(np.log(base["close"].to_numpy()))
    np.testing.assert_allclose(r_adj, r_orig)


def test_unexplained_gap_guard():
    d = pl.DataFrame({"symbol": ["A"] * 3, "date": [dt.date(2024, 1, i) for i in (2, 3, 4)],
                      "first_open": [100.0, 101.0, 50.0], "last_close": [100.0, 100.5, 50.2]})
    flagged = unexplained_gaps(d)
    assert flagged["date"].to_list() == [dt.date(2024, 1, 4)]
