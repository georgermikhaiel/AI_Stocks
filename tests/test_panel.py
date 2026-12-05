import datetime as dt

import numpy as np
import polars as pl
import pytest

from aistocks.panel import build_panel, ffill_close
from conftest import et_to_utc, synth_long


def _one(d, minute, sym="AAA", px=10.0):
    return (et_to_utc(d, minute), sym, px, px, px, px, 7)


def _df(rows):
    return pl.DataFrame(rows, schema={"ts_utc": pl.Datetime("ns", "UTC"), "symbol": pl.Utf8, "open": pl.Float64,
                                      "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
                                      "volume": pl.Int64}, orient="row")


def test_slot_mapping_and_regular_session_filter(dst_sessions):
    d = dst_sessions[0].date
    rows = [_one(d, 9 * 60 + 29, px=1), _one(d, 9 * 60 + 30, px=2), _one(d, 15 * 60 + 59, px=3), _one(d, 16 * 60, px=4)]
    p = build_panel(_df(rows), dst_sessions, ["AAA"])
    assert p.observed[0, :, 0].sum() == 2
    assert p.close[0, 0, 0] == 2 and p.close[0, 389, 0] == 3
    assert np.isnan(p.close[0, 1, 0]) and p.volume[0, 1, 0] == 0


def test_dst_same_wall_clock_same_slot(dst_sessions):
    before = [s for s in dst_sessions if s.date < dt.date(2024, 3, 10)][-1].date
    after = [s for s in dst_sessions if s.date > dt.date(2024, 3, 10)][0].date
    rows = [_one(before, 10 * 60), _one(after, 10 * 60)]
    assert rows[0][0].hour == 15 and rows[1][0].hour == 14  # UTC differs by one hour
    p = build_panel(_df(rows), dst_sessions, ["AAA"])
    i_b, i_a = p.dates.index(before), p.dates.index(after)
    assert p.observed[i_b, 30, 0] and p.observed[i_a, 30, 0]
    assert p.observed.sum() == 2


def test_early_close_drops_post_close_bars(early_close_sessions):
    d = dt.date(2024, 11, 29)
    rows = [_one(d, 12 * 60 + 59, px=5), _one(d, 13 * 60, px=6), _one(d, 15 * 60 + 59, px=7)]
    p = build_panel(_df(rows), early_close_sessions, ["AAA"])
    i = p.dates.index(d)
    assert p.n_bars[i] == 210 and p.observed[i].sum() == 1 and p.close[i, 209, 0] == 5
    assert not p.in_session[i, 210:].any() and p.in_session[i, :210].all()


def test_duplicates_and_subminute_rejected(dst_sessions):
    d = dst_sessions[0].date
    with pytest.raises(ValueError, match="duplicate"):
        build_panel(_df([_one(d, 600), _one(d, 600)]), dst_sessions, ["AAA"])
    bad = _df([_one(d, 600)]).with_columns(pl.col("ts_utc") + pl.duration(seconds=1))
    with pytest.raises(ValueError, match="whole minutes"):
        build_panel(bad, dst_sessions, ["AAA"])


def test_full_synthetic_matches_long_frame(early_close_sessions, syms):
    df = synth_long(early_close_sessions, syms, seed=3)
    p = build_panel(df, early_close_sessions, syms)
    expected_regular = sum(s.n_bars for s in early_close_sessions) * len(syms)
    assert p.observed.sum() == expected_regular
    assert np.isfinite(p.close[p.observed]).all() and np.isnan(p.close[~p.observed]).all()


def test_ffill_oracle_and_no_cross_session_fill(dst_sessions):
    d0, d1 = dst_sessions[0].date, dst_sessions[1].date
    rows = [_one(d0, 570, px=1.0), _one(d0, 573, px=2.0), _one(d1, 572, px=3.0)]
    p = build_panel(_df(rows), dst_sessions, ["AAA"])
    cff, st = ffill_close(p)
    np.testing.assert_array_equal(cff[0, :6, 0], [1, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(st[0, :6, 0], [0, 1, 2, 0, 1, 2])
    assert np.isnan(cff[1, :2, 0]).all() and cff[1, 2, 0] == 3.0  # session 1 does not inherit session 0
    assert np.isnan(st[1, 0, 0])


def test_rejects_naive_timestamps_and_noncontiguous_subset(dst_sessions, panel_full):
    d = dst_sessions[0].date
    naive = _df([_one(d, 600)]).with_columns(pl.col("ts_utc").dt.replace_time_zone(None))
    with pytest.raises(ValueError, match="UTC"):
        build_panel(naive, dst_sessions, ["AAA"])
    with pytest.raises(ValueError, match="contiguous"):
        panel_full.subset([0, 2])
    assert panel_full.subset([1, 2, 3]).shape[0] == 3
