"""Tests added to kill surviving mutants found by mutation testing (docs/experiments/P0_mutation_testing.md)."""
import datetime as dt

import numpy as np
import polars as pl
import pytest

from aistocks import calendar
from aistocks.accounting import breakeven_cost_rate, simulate
from aistocks.corporate_actions import unexplained_gaps
from aistocks.features import RET_LOOKBACKS, RV_WINDOWS, compute_features, first_open
from aistocks.panel import build_panel, ffill_close
from aistocks.stats import (bootstrap_mean_ci, rank_ic, sharpe, sharpe_se_iid,
                            stationary_bootstrap_indices)
from conftest import synth_long

EXPECTED_FEATURES = {"ret_1m", "ret_5m", "ret_15m", "ret_30m", "ret_60m", "ret_since_open", "gap", "prev_session_ret",
                     "rv_15m", "rv_60m", "relvol_15m", "staleness", "minutes_since_open", "minutes_to_close"}


def test_feature_names_and_every_lookback_oracle(panel_full):
    f = compute_features(panel_full)
    assert set(f) == EXPECTED_FEATURES
    assert RET_LOOKBACKS == (1, 5, 15, 30, 60)
    c = panel_full.close
    s, k, a = 5, 200, 3
    for L in RET_LOOKBACKS:
        assert f[f"ret_{L}m"][s, k, a] == pytest.approx(np.log(c[s, k, a] / c[s, k - L, a]), rel=1e-5), L
        assert f[f"ret_{L}m"][s, L, a] == pytest.approx(np.log(c[s, L, a] / c[s, 0, a]), rel=1e-5), L  # first valid
        assert np.isnan(f[f"ret_{L}m"][s, L - 1, a])
    _, st = ffill_close(panel_full)
    np.testing.assert_array_equal(f["staleness"], st.astype(np.float32))


def test_rolling_window_first_valid_value(panel_full):
    """rv at k = L-1 uses slots 0..L-1 where the slot-0 1-min return is undefined (treated as 0)."""
    f = compute_features(panel_full)
    c = panel_full.close
    s, a = 2, 1
    for L in RV_WINDOWS:
        r1 = np.diff(np.log(c[s, :L, a]))  # returns at slots 1..L-1
        assert f[f"rv_{L}m"][s, L - 1, a] == pytest.approx(np.sqrt((r1**2).sum()), rel=1e-4)
        assert np.isnan(f[f"rv_{L}m"][s, L - 2, a])
    vs = panel_full.volume[6, :15, a].sum()
    assert np.isfinite(f["relvol_15m"][6, 14, a]) and np.isnan(f["relvol_15m"][6, 13, a])


def test_open_features_available_from_first_bar_and_asset_without_trades(early_close_sessions):
    syms = ["A", "B"]
    df = synth_long(early_close_sessions, syms, seed=9, extended_hours=False)
    d3 = early_close_sessions[3].date
    et_date = pl.col("ts_utc").dt.convert_time_zone("America/New_York").dt.date()
    et_min = pl.col("ts_utc").dt.convert_time_zone("America/New_York").dt.hour().cast(pl.Int32) * 60 + \
        pl.col("ts_utc").dt.convert_time_zone("America/New_York").dt.minute().cast(pl.Int32)
    # A: no trades at all on session 3 (halt); B: first trade at slot 7 on session 3
    df = df.filter(~((pl.col("symbol") == "A") & (et_date == d3)))
    df = df.filter(~((pl.col("symbol") == "B") & (et_date == d3) & (et_min < 570 + 7)))
    p = build_panel(df, early_close_sessions, syms)
    fo, slot = first_open(p)
    assert slot[3, 0] == p.shape[1] and np.isnan(fo[3, 0])
    assert slot[3, 1] == 7 and fo[3, 1] == p.open[3, 7, 1]
    f = compute_features(p)
    assert np.isnan(f["ret_since_open"][3, :, 0]).all() and np.isnan(f["gap"][3, :, 0]).all()
    assert np.isnan(f["ret_since_open"][3, 6, 1])
    assert f["ret_since_open"][3, 7, 1] == pytest.approx(np.log(p.close[3, 7, 1] / p.open[3, 7, 1]), abs=1e-6)
    assert np.isfinite(f["gap"][3, 7, 1])


def test_ffill_masks_after_early_close(panel_full):
    cff, st = ffill_close(panel_full)
    i = int(np.argmin(panel_full.n_bars))
    assert np.isnan(cff[i, 210:]).all() and np.isnan(st[i, 210:]).all() and np.isfinite(cff[i, 209]).all()


def test_simulate_rejects_1d_and_breakeven_zero_turnover():
    with pytest.raises(ValueError, match="T, A"):
        simulate(np.zeros(3), np.zeros(3), 0.0)
    assert np.isnan(breakeven_cost_rate(np.zeros((4, 2)), np.ones((4, 2)) * 0.01))
    w = np.array([[0.1], [0.1]])
    be = breakeven_cost_rate(w, np.array([[0.05], [0.05]]))
    # tiny turnover (0.1 then ~0.0005): breakeven must still be computed
    assert np.isfinite(be) and be > 0


def test_rank_ic_edge_cases():
    pred = np.array([[1, 2, 3, 4, 5, np.nan], [1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1], [1, 2, 3, 4, 5, 6]], float)
    targ = np.array([[1, 2, 3, 4, 5, 9], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, np.nan]], float)
    ic = rank_ic(pred, targ, min_assets=5)
    assert ic[0] == pytest.approx(1.0)  # exactly 5 valid pairs is enough; NaN pair dropped
    assert ic[1] == pytest.approx(1.0)  # a too-small row earlier must not stop the loop
    assert np.isnan(ic[2])  # constant predictions: undefined
    assert ic[3] == pytest.approx(-1.0)  # NaN on the target side also dropped
    assert np.isnan(rank_ic(pred[:1], targ[:1], min_assets=6)[0])


def test_stationary_bootstrap_exact_structure():
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(50, 1e9, rng)  # p(new block) ~ 0 -> one circular run
    assert np.all(np.diff(idx) % 50 == 1)
    idx1 = stationary_bootstrap_indices(2000, 1.0, np.random.default_rng(1))  # every element a new block -> iid
    assert abs(np.mean(np.diff(idx1) % 2000 == 1) - 1 / 2000) < 0.01
    many = np.concatenate([stationary_bootstrap_indices(100, 5, np.random.default_rng(i)) for i in range(300)])
    counts = np.bincount(many, minlength=100)
    assert counts.min() > 0.7 * counts.mean() and counts.max() < 1.3 * counts.mean()  # uniform marginal
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(0, 5, rng)
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(10, 0.5, rng)
    assert stationary_bootstrap_indices(1, 5, rng).tolist() == [0]


def test_bootstrap_ci_matches_normal_theory_for_iid():
    x = np.random.default_rng(3).normal(0, 1, 2000)
    m, lo, hi = bootstrap_mean_ci(x, mean_block=1, n_boot=4000, seed=0)
    se = x.std(ddof=1) / np.sqrt(len(x))
    assert lo == pytest.approx(m - 1.96 * se, abs=0.15 * se)
    assert hi == pytest.approx(m + 1.96 * se, abs=0.15 * se)


def test_sharpe_edge_cases():
    assert np.isnan(sharpe(np.full(10, 0.01), 252))
    assert np.isnan(sharpe_se_iid(1.0, 0.0))
    assert sharpe_se_iid(2.0, 1.0, 1) == pytest.approx(np.sqrt(3.0))
    assert sharpe_se_iid(-2.0, 1.0, 1) == pytest.approx(np.sqrt(3.0))


def test_gap_guard_uses_previous_day_only():
    d = pl.DataFrame({"symbol": ["A"] * 4, "date": [dt.date(2024, 1, i) for i in (2, 3, 4, 5)],
                      "first_open": [100.0, 60.0, 61.0, 50.0], "last_close": [100.0, 61.0, 61.5, 50.5]})
    flagged = unexplained_gaps(d, threshold=0.25)["date"].to_list()
    assert flagged == [dt.date(2024, 1, 3)]  # 61->50 is only -0.2; 100->60 is -0.51
    exactly = pl.DataFrame({"symbol": ["A"] * 2, "date": [dt.date(2024, 1, 2), dt.date(2024, 1, 3)],
                            "first_open": [100.0, 100.0 * np.exp(0.25)], "last_close": [100.0, 128.0]})
    assert unexplained_gaps(exactly, threshold=0.25).height == 0  # strictly greater than threshold


def _rank_ic_reference(p, t, min_assets=5):
    from scipy.stats import spearmanr
    out = np.full(p.shape[0], np.nan)
    for i in range(p.shape[0]):
        m = np.isfinite(p[i]) & np.isfinite(t[i])
        if m.sum() >= min_assets and np.ptp(p[i, m]) > 0 and np.ptp(t[i, m]) > 0:
            out[i] = spearmanr(p[i, m], t[i, m]).statistic
    return out


def test_vectorised_rank_ic_matches_scipy_reference():
    rng = np.random.default_rng(11)
    p = np.round(rng.normal(size=(300, 12)), 1)  # rounding creates ties
    t = rng.normal(size=(300, 12))
    p[rng.random(p.shape) < 0.2] = np.nan
    t[rng.random(t.shape) < 0.2] = np.nan
    np.testing.assert_allclose(rank_ic(p, t), _rank_ic_reference(p, t), atol=1e-12, equal_nan=True)
