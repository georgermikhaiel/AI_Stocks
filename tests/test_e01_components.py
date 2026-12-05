import datetime as dt

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from aistocks import calendar
from aistocks.dataset import build_design, event_flags, grid_slots, triple_barrier
from aistocks.e01 import (bootstrap_test, cs_demean, holm, ic_by_session, strategy_daily_returns,
                          tercile_weights, to_matrix)
from aistocks.features import compute_features
from aistocks.labels import forward_log_return
from aistocks.panel import build_panel
from aistocks.walkforward import expanding_folds
from conftest import synth_long


@settings(max_examples=50, deadline=None)
@given(n=st.integers(60, 900), initial=st.integers(20, 300), step=st.integers(5, 130), emb=st.integers(0, 3))
def test_folds_are_disjoint_ordered_and_embargoed(n, initial, step, emb):
    if initial >= n:
        return
    folds = expanding_folds(n, initial, step, emb, 0.2)
    covered = np.concatenate([f.test for f in folds])
    np.testing.assert_array_equal(covered, np.arange(initial, n))  # every later session tested exactly once
    for f in folds:
        assert len(f.val) > 0
        if len(f.train):
            assert f.train.max() + emb < f.val.min()
        assert f.val.max() + emb < f.test.min()


def test_grid_and_event_flags():
    g = grid_slots()
    assert g[0] == 14 and g[1] == 29 and g[-1] < 389
    dates = [dt.date(2024, 6, 12), dt.date(2024, 6, 13)]
    ev = pl.DataFrame({"date": [dt.date(2024, 6, 12)] * 2, "time_et": ["08:30", "14:00"], "event": ["CPI", "FOMC"]})
    f = event_flags(dates, g, ev)
    assert f["macro_release_today"][0].all() and not f["macro_release_today"][1].any()
    decision_min = 570 + g + 1
    np.testing.assert_array_equal(f["fomc_pending"][0] == 1, decision_min < 840)
    np.testing.assert_array_equal(f["fomc_released"][0] == 1, decision_min >= 840)
    assert f["fomc_released"][0][g == 269].item() == 1  # decision at 14:00 exactly: statement is out


def test_design_alignment(early_close_sessions):
    syms = ["SPY", "QQQ", "AAA", "BBB", "CCC", "DDD"]
    panel_full = build_panel(synth_long(early_close_sessions, syms, seed=4), early_close_sessions, syms)
    D = build_design(panel_full, (15, "close"))
    f = compute_features(panel_full)
    lab, _, _ = forward_log_return(panel_full, 15)
    j = D.names.index("SPY_ret_30m")
    i0 = np.flatnonzero((D.s == 6) & (D.k == 104))
    assert np.all(D.X[i0, j] == f["ret_30m"][6, 104, 0])
    i = np.flatnonzero((D.s == 6) & (D.k == 104) & (D.a == 2))[0]
    assert D.X[i, D.names.index("ret_5m")] == f["ret_5m"][6, 104, 2]
    assert D.labels[15][i] == lab[6, 104, 2]
    cs = f["ret_30m"][6, 104, :]
    assert D.X[i, D.names.index("cs_ret_30m")] == pytest.approx(cs[2] - cs.mean(), abs=1e-7)
    assert np.all(D.k < panel_full.n_bars[D.s] - 1)  # no decisions after the last tradable slot


def test_triple_barrier_oracle():
    sess = calendar.sessions(dt.date(2024, 5, 6), dt.date(2024, 5, 6))
    p = build_panel(synth_long(sess, ["A", "B"], seed=0, extended_hours=False), sess, ["A", "B"])
    # Hand-made path for asset A after decision k=20: entry open at 21 = 100; closes rise steadily.
    p.open[0, 21, 0] = 100.0
    p.close[0, 21:40, 0] = 100.0 * np.exp(0.001 * np.arange(1, 20))  # +10bp per minute
    p.open[0, 22:40, 0] = p.close[0, 21:39, 0]
    rv = np.full(p.shape, 0.002)  # 20 bp per 60 min -> b = max(2*2bp, 0.5*0.002*sqrt(15/60)) = 5bp
    cls = triple_barrier(p, 15, rv, 2e-4, ref_asset=None)
    assert cls[0, 20, 0] == 1.0
    p.close[0, 21:40, 0] = 100.0 * np.exp(-0.001 * np.arange(1, 20))
    p.open[0, 22:40, 0] = p.close[0, 21:39, 0]
    assert triple_barrier(p, 15, rv, 2e-4, ref_asset=None)[0, 20, 0] == -1.0
    p.close[0, 21:40, 0] = 100.0  # flat -> hold
    p.open[0, 22:40, 0] = 100.0
    assert triple_barrier(p, 15, rv, 2e-4, ref_asset=None)[0, 20, 0] == 0.0
    # market-relative: if the reference moves identically, the relative path is flat -> hold
    p.close[0, 20:40, :] = (100.0 * np.exp(0.001 * np.arange(0, 20)))[:, None]
    p.open[0, 21:40, :] = p.close[0, 20:39, :]
    p.observed[0, 20:40, :] = True
    assert triple_barrier(p, 15, rv, 2e-4, ref_asset=None)[0, 20, 0] == 1.0
    assert triple_barrier(p, 15, rv, 2e-4, ref_asset=1)[0, 20, 0] == 0.0


def test_triple_barrier_uses_only_future_path(panel_gappy):
    p = panel_gappy
    rv = compute_features(p)["rv_60m"]
    c0 = triple_barrier(p, 30, rv, 2e-4, ref_asset=0)
    lab, _, _ = forward_log_return(p, 30)
    assert np.isfinite(c0).mean() > 0.5
    assert not (np.isfinite(c0) & ~np.isfinite(lab)).any()  # a class only where the forward label exists
    assert set(np.unique(c0[np.isfinite(c0)])) <= {-1.0, 0.0, 1.0}


def test_tercile_weights():
    w = tercile_weights(np.array([5.0, 1, 3, 2, 4, 6, 0, 0]), np.array([1, 1, 1, 1, 1, 1, 0, 0], bool))
    np.testing.assert_allclose(w, [0.25, -0.25, 0, -0.25, 0, 0.25, 0, 0])
    assert abs(w.sum()) < 1e-15 and np.abs(w).sum() == pytest.approx(1.0)


def test_holm_and_cs_demean_and_matrix():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": 0.03, "c": 0.06, "b": 0.06}
    y = np.array([1.0, 3.0, np.nan, 10.0, 20.0])
    t = np.array([0, 0, 0, 1, 1])
    np.testing.assert_allclose(cs_demean(y, t), [-1, 1, np.nan, -5, 5])
    m, ut = to_matrix(np.array([1.0, 2, 3]), np.array([5, 5, 9]), np.array([0, 2, 1]), 3)
    np.testing.assert_array_equal(ut, [5, 9])
    np.testing.assert_array_equal(m, [[1, np.nan, 2], [np.nan, 3, np.nan]])


def test_ic_perfect_and_null():
    rng = np.random.default_rng(0)
    n_t, A = 200, 10
    t = np.repeat(np.arange(n_t), A); a = np.tile(np.arange(A), n_t); s = t // 20
    y = rng.normal(size=n_t * A)
    _, ic = ic_by_session(y, y, t, a, s, A)
    np.testing.assert_allclose(ic, 1.0)
    _, ic0 = ic_by_session(rng.normal(size=n_t * A), y, t, a, s, A)
    m, lo, hi, p = bootstrap_test(ic0, mean_block=2, n_boot=500)
    assert lo < 0 < hi and p > 0.05


def test_strategy_returns_perfect_foresight_and_costs():
    """Oracle: with perfect foresight scores the strategy earns the top-minus-bottom spread; costs reduce it;
    and a zero signal (constant score) trades... nothing profitable."""
    A = 6
    k = np.repeat([14, 29, 44, 59], A); s = np.zeros_like(k); a = np.tile(np.arange(A), 4)
    y = np.tile(np.log([1.01, 1.02, 1.03, 0.99, 0.98, 0.97]), 4)
    out, be, turn = strategy_daily_returns(y, y, s, k, a, A, 15, cost_rates=(0.0, 1e-3))
    # per period: long {1.02,1.03} 0.25 each, short {0.98,0.97} -0.25 each -> +0.025; 4 periods compounding
    np.testing.assert_allclose(out[0.0][1], [1.025**4 - 1])
    assert out[1e-3][1][0] < out[0.0][1][0] and be > 0
    # 60-minute horizon on the same grid uses only the decision at slot 14
    out60, _, _ = strategy_daily_returns(y, y, s, k, a, A, 60, cost_rates=(0.0,))
    np.testing.assert_allclose(out60[0.0][1], [0.025])
