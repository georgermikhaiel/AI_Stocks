"""E03 prerequisite 2: SEC filing times -> earnings sessions, and the quarterly-release selection rule."""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import polars as pl

from aistocks import calendar, config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "corporate_actions"))
import build_earnings_table as bet  # noqa: E402

NY = bet.NY


def et(*a):
    return dt.datetime(*a, tzinfo=NY)


def test_utc_acceptance_converts_to_new_york_time_across_dst():
    assert bet.to_et("2023-02-02T21:30:33.000Z").strftime("%H:%M") == "16:30"  # EST
    assert bet.to_et("2023-05-04T20:30:43.000Z").strftime("%H:%M") == "16:30"  # EDT


def test_session_mapping_open_close_weekend_and_early_close():
    S = calendar.sessions(dt.date(2024, 11, 25), dt.date(2024, 12, 6))
    assert bet.to_session(et(2024, 11, 26, 7, 0), S) == dt.date(2024, 11, 26)   # pre-market: same session
    assert bet.to_session(et(2024, 11, 26, 11, 0), S) == dt.date(2024, 11, 26)  # during the session
    assert bet.to_session(et(2024, 11, 26, 16, 30), S) == dt.date(2024, 11, 27)  # after close: next session
    assert bet.to_session(et(2024, 11, 29, 14, 0), S) == dt.date(2024, 12, 2)    # after the 13:00 early close
    assert bet.to_session(et(2024, 11, 28, 9, 0), S) == dt.date(2024, 11, 29)    # Thanksgiving: next session
    assert bet.to_session(et(2024, 11, 30, 9, 0), S) == dt.date(2024, 12, 2)     # Saturday


def test_selection_drops_first_week_and_second_filings_keeps_late_quarter_results():
    rows = [("TSLA", et(2024, 4, 2, 9, 5)), ("TSLA", et(2024, 4, 23, 16, 9)), ("TSLA", et(2024, 7, 23, 16, 5)),
            ("JNJ", et(2023, 7, 20, 7, 15)), ("JNJ", et(2023, 8, 30, 7, 46)), ("JNJ", et(2023, 10, 17, 7, 0)),
            ("COST", et(2024, 3, 7, 16, 15)), ("COST", et(2024, 5, 30, 16, 15)), ("COST", et(2024, 9, 26, 16, 17))]
    kept, excl = bet.select_quarterly(pl.DataFrame({"symbol": [r[0] for r in rows], "et": [r[1] for r in rows]}))
    k = {(r["symbol"], r["et"].date()) for r in kept.iter_rows(named=True)}
    assert ("TSLA", dt.date(2024, 4, 2)) not in k and ("TSLA", dt.date(2024, 4, 23)) in k
    assert ("JNJ", dt.date(2023, 7, 20)) in k and ("JNJ", dt.date(2023, 8, 30)) not in k
    assert ("COST", dt.date(2024, 9, 26)) in k  # 16-week fiscal Q4: late in the calendar quarter, still results
    assert kept.height + excl.height == len(rows)


def test_committed_table_is_dev_only_and_complete():
    t = pl.read_csv(config.ROOT / "data/events/earnings.csv").with_columns(pl.col("session").str.to_date())
    assert t["session"].max() < config.HOLDOUT_FIRST_SESSION
    assert t.group_by("symbol").len()["len"].min() >= 13
    assert t.select(pl.struct("symbol", "session").is_unique().all()).item()
