"""E03 prerequisite 1: subsampled 5-minute realised variance, HAR terms and targets.

The oracle re-derives RV² from the long bar frame with plain Python loops (no shared code with volatility.py)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from aistocks import calendar, config
from aistocks.panel import build_panel
from aistocks.volatility import HAR_WINDOWS, har_terms, interval_coverage, realised_variance, target_variance

from conftest import synth_long


def oracle_rv2(df: pl.DataFrame, sess, sym) -> float:
    loc = pl.col("ts_utc").dt.convert_time_zone(config.TZ)
    g = (df.filter(pl.col("symbol") == sym)
           .with_columns(loc.dt.date().alias("d"), (loc.dt.hour().cast(pl.Int32) * 60 + loc.dt.minute() - 570).alias("m"))
           .filter((pl.col("d") == sess.date) & (pl.col("m") >= 0) & (pl.col("m") < sess.n_bars)).sort("m"))
    bars = {m: (o, c) for m, o, c in zip(g["m"], g["open"], g["close"])}
    first = min(bars)
    price = {0: bars[first][0]}
    last = bars[first][0]
    for t in range(1, sess.n_bars + 1):
        if t - 1 in bars:
            last = bars[t - 1][1]
        price[t] = last
    total = 0.0
    for o in range(5):
        pts = list(range(o, sess.n_bars + 1, 5))
        total += sum((np.log(price[b]) - np.log(price[a])) ** 2 for a, b in zip(pts[:-1], pts[1:]))
    return total / 5


@pytest.mark.parametrize("fixture", ["panel_full", "panel_gappy"])
def test_rv_matches_loop_oracle(request, fixture, early_close_sessions, syms):
    p = request.getfixturevalue(fixture)
    seed, drop = (1, 0.0) if fixture == "panel_full" else (2, 0.3)
    df = synth_long(early_close_sessions, syms, seed=seed, drop_frac=drop)
    rv2 = realised_variance(p)
    cov = interval_coverage(p)
    for i, sess in enumerate(early_close_sessions):
        for j, s in enumerate(syms):
            if not np.isfinite(rv2[i, j]):
                assert cov[i, j] < 0.8 or p.observed[i, :6, j].sum() == 0
                continue
            assert rv2[i, j] == pytest.approx(oracle_rv2(df, sess, s), rel=1e-10)
    assert np.isfinite(rv2).all() if fixture == "panel_full" else np.isfinite(rv2).mean() > 0.9


def test_early_close_uses_shorter_grid(panel_full, early_close_sessions):
    i = [s.date.isoformat() for s in early_close_sessions].index("2024-11-29")
    assert panel_full.n_bars[i] == 210
    # Prices after 13:00 must not exist in the panel, and RV is finite with the 42-interval grid.
    assert not panel_full.observed[i, 210:].any()
    assert np.isfinite(realised_variance(panel_full)[i]).all()
    assert interval_coverage(panel_full)[i].min() == 1.0


def test_constant_prices_give_zero_and_scaling_is_quadratic():
    sess = calendar.sessions(dt.date(2024, 7, 10), dt.date(2024, 7, 10))
    df = synth_long(sess, ["A"], seed=3, extended_hours=False)
    p = build_panel(df, sess, ["A"])
    base = realised_variance(p)[0, 0]
    # Doubling every log return quadruples RV².
    lp0 = np.log(df["open"][0])
    df2 = df.with_columns([(np.exp(lp0 + 2 * (pl.col(c).log() - lp0))).alias(c) for c in ("open", "high", "low", "close")])
    assert realised_variance(build_panel(df2, sess, ["A"]))[0, 0] == pytest.approx(4 * base, rel=1e-9)
    df3 = df.with_columns([pl.lit(50.0).alias(c) for c in ("open", "high", "low", "close")])
    assert realised_variance(build_panel(df3, sess, ["A"]))[0, 0] == 0.0


def test_random_walk_rv_is_unbiased():
    """Pure random walk with per-minute sd 1e-3: E[RV²] = n·1e-6 (full session, no noise)."""
    sess = calendar.sessions(dt.date(2024, 1, 8), dt.date(2024, 2, 16))
    p = build_panel(synth_long(sess, ["A", "B"], seed=4, extended_hours=False), sess, ["A", "B"])
    rv2 = realised_variance(p)
    # Offset o loses its first o minutes: expected 390 - 2 = 388 minutes of variance on average.
    assert rv2.mean() == pytest.approx(388e-6, rel=0.05)


def test_microstructure_noise_inflates_one_minute_rv_more():
    rng = np.random.default_rng(7)
    sess = calendar.sessions(dt.date(2024, 1, 8), dt.date(2024, 1, 26))
    df = synth_long(sess, ["A"], seed=5, extended_hours=False)
    noisy = df.with_columns((pl.col("close") * np.exp(rng.normal(0, 1e-3, df.height))).alias("close"))
    p0, p1 = build_panel(df, sess, ["A"]), build_panel(noisy, sess, ["A"])
    infl5 = realised_variance(p1).mean() / realised_variance(p0).mean()
    lc0, lc1 = np.log(p0.close), np.log(p1.close)
    infl1 = np.nansum(np.diff(lc1, axis=1) ** 2) / np.nansum(np.diff(lc0, axis=1) ** 2)
    assert infl1 > 2.5 and infl5 < 1.6


def test_missing_rules(early_close_sessions, syms):
    df = synth_long(early_close_sessions, syms, seed=6, extended_hours=False)
    loc = pl.col("ts_utc").dt.convert_time_zone(config.TZ)
    df = df.with_columns(loc.dt.date().alias("d"), (loc.dt.hour().cast(pl.Int32) * 60 + loc.dt.minute() - 570).alias("m"))
    d0 = early_close_sessions[0].date
    drop = (
        ((pl.col("symbol") == "AAA") & (pl.col("d") == d0) & (pl.col("m") < 6))  # first print at 09:36: missing
        | ((pl.col("symbol") == "BBB") & (pl.col("d") == d0) & (pl.col("m") < 5))  # first print at 09:35: allowed
        # CCC: 16 of 78 intervals empty (79.5% < 80%): missing. DDD: 15 empty (80.8%): kept.
        | ((pl.col("symbol") == "CCC") & (pl.col("d") == d0) & (pl.col("m") >= 100) & (pl.col("m") < 180))
        | ((pl.col("symbol") == "DDD") & (pl.col("d") == d0) & (pl.col("m") >= 100) & (pl.col("m") < 175))
    )
    p = build_panel(df.filter(~drop).drop("d", "m"), early_close_sessions, syms)
    rv2 = realised_variance(p)
    assert np.isnan(rv2[0, 0]) and np.isfinite(rv2[0, 1])
    assert np.isnan(rv2[0, 2]) and np.isfinite(rv2[0, 3])
    assert np.isfinite(rv2[1:]).all() and np.isfinite(rv2[0, 4:]).all()


def test_rv_ignores_extended_hours_and_other_sessions(early_close_sessions, syms):
    df = synth_long(early_close_sessions, syms, seed=8)
    base = realised_variance(build_panel(df, early_close_sessions, syms))
    loc = pl.col("ts_utc").dt.convert_time_zone(config.TZ)
    m = loc.dt.hour().cast(pl.Int32) * 60 + loc.dt.minute()
    d3 = early_close_sessions[3].date
    rng = np.random.default_rng(0)
    shock = pl.Series(np.exp(rng.normal(0, 0.05, df.height)))
    # Scramble every pre/post-market bar, and every bar of session 3.
    tamper = (m < 570) | (m >= 960) | (loc.dt.date() == d3)
    df2 = df.with_columns(pl.when(tamper).then(pl.col("close") * shock).otherwise(pl.col("close")).alias("close"))
    rv2 = realised_variance(build_panel(df2, early_close_sessions, syms))
    keep = np.arange(len(early_close_sessions)) != 3
    np.testing.assert_array_equal(rv2[keep], base[keep])
    assert not np.allclose(rv2[3], base[3])


def test_har_terms_and_targets_window_rules():
    rng = np.random.default_rng(1)
    S, A = 60, 3
    rv2 = rng.lognormal(-9, 0.5, (S, A))
    rv2[30, 0] = np.nan  # one gap: 5- and 22-session terms survive
    rv2[40:42, 1] = np.nan  # two gaps: 5-session term missing where both fall in the window
    h = har_terms(rv2)
    assert np.isnan(h["har_22"][20]).all() and np.isfinite(h["har_22"][21]).all()
    assert h["har_1"][10, 2] == pytest.approx(np.log(rv2[10, 2]))
    assert h["har_5"][32, 0] == pytest.approx(np.log(np.nanmean(rv2[28:33, 0])))
    assert np.isnan(h["har_1"][30, 0])
    assert np.isnan(h["har_5"][42, 1]) and np.isfinite(h["har_5"][39, 1]) and np.isfinite(h["har_5"][41 + 4, 1])
    assert np.isnan(h["har_5"][44, 1]) and np.isfinite(h["har_5"][45, 1])
    assert h["har_22"][45, 1] == pytest.approx(np.log(np.nanmean(rv2[24:46, 1])))
    # Causality: changing sessions after d does not change HAR terms at d.
    rv2b = rv2.copy()
    rv2b[33:] *= 7
    hb = har_terms(rv2b)
    for k in h:
        np.testing.assert_array_equal(h[k][:33], hb[k][:33])
    assert [L for L, _ in HAR_WINDOWS] == [1, 5, 22]

    t1, t5 = target_variance(rv2, 1), target_variance(rv2, 5)
    assert t1[10, 2] == rv2[11, 2]
    assert t5[10, 2] == pytest.approx(rv2[11:16, 2].mean())
    assert np.isnan(t1[29, 0]) and np.isnan(t5[25, 0]) and np.isfinite(t5[30, 0])
    assert np.isnan(t1[-1]).all() and np.isnan(t5[-5:]).all() and np.isfinite(t5[-6, 2])
    # Targets at d depend only on sessions d+1..d+H.
    rv2c = rv2.copy()
    rv2c[:11] *= 3
    rv2c[16:] *= 3
    assert target_variance(rv2c, 5)[10, 2] == t5[10, 2]
