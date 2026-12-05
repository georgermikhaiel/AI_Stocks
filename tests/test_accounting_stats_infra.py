import datetime as dt
import json

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra.numpy import arrays

from aistocks import io, tracking
from aistocks.accounting import breakeven_cost_rate, simulate
from aistocks.stats import (bootstrap_mean_ci, rank_ic, sharpe, sharpe_se_iid,
                            stationary_bootstrap_indices)


# ---------------- accounting ----------------

def test_simulate_hand_computed():
    # two assets, two periods, 10 bp one-way cost
    w = np.array([[0.5, -0.5], [1.0, 0.0]])
    r = np.array([[0.02, -0.01], [0.05, 0.03]])
    c = 0.001
    res = simulate(w, r, c)
    # t0: trade 0.5 + 0.5 = 1.0 -> cost 0.001; pnl = 0.5*0.02 + (-0.5)(-0.01) = 0.015
    E1 = 1 - 0.001 + 0.015
    # held after t0: [0.5*1.02, -0.5*0.99] = [0.51, -0.495]
    # t1: target [E1, 0]; traded |E1-0.51| + 0.495
    traded = abs(E1 - 0.51) + 0.495
    E2 = E1 - c * traded + E1 * 0.05
    np.testing.assert_allclose(res.equity, [1.0, E1, E2])
    np.testing.assert_allclose(res.turnover, [1.0, traded / E1])
    np.testing.assert_allclose(res.gross_returns, [0.015, 0.05])


def test_constant_weight_compounds_and_rebalances_only_for_costs():
    r = np.array([[0.01], [-0.02], [0.03]])
    free = simulate(np.ones((3, 1)), r, 0.0)
    assert free.turnover[1:] == pytest.approx([0, 0], abs=1e-15)
    assert free.equity[-1] == pytest.approx(1.01 * 0.98 * 1.03)
    # With costs paid from cash, keeping weight exactly 1 requires selling the cost amount back:
    c = 0.002
    res = simulate(np.ones((3, 1)), r, c)
    E1 = 1 - c + 0.01
    assert res.equity[1] == pytest.approx(E1)
    assert res.turnover[1] == pytest.approx(c / E1)


def test_zero_weights_do_nothing():
    res = simulate(np.zeros((5, 3)), np.random.default_rng(0).normal(0, 0.01, (5, 3)), 0.01)
    assert np.all(res.equity == 1.0) and np.all(res.costs == 0)


@settings(max_examples=60, deadline=None)
@given(w=arrays(float, (6, 3), elements=st.floats(-1, 1)), r=arrays(float, (6, 3), elements=st.floats(-0.05, 0.05)),
       c=st.floats(0, 0.005))
def test_costs_properties(w, r, c):
    a, b = simulate(w, r, 0.0), simulate(w, r, c)
    assert np.all(b.net_returns <= b.gross_returns + 1e-15)
    np.testing.assert_allclose(b.net_returns, b.gross_returns - b.costs, atol=1e-12)
    assert np.all(b.costs >= 0)
    np.testing.assert_allclose(a.net_returns, a.gross_returns, rtol=0, atol=1e-12)
    # single period: equity is non-increasing in the cost rate (multi-period is path dependent)
    one_free, one_cost = simulate(w[:1], r[:1], 0.0), simulate(w[:1], r[:1], c)
    assert one_cost.equity[-1] <= one_free.equity[-1] + 1e-15


def test_breakeven_cost():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, (400, 4))
    w = np.where(rng.random((400, 4)) < 0.5, 0.25, -0.25) * np.sign(r + rng.normal(0, 0.02, r.shape))
    be = breakeven_cost_rate(w, r)
    assert be > 0
    res = simulate(w, r, be)
    assert abs(res.net_returns.sum()) < 0.02 * abs(res.gross_returns.sum())


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_simulate_rejects_non_finite(bad):
    r = np.zeros((2, 2)); r[1, 1] = bad
    with pytest.raises(ValueError):
        simulate(np.zeros((2, 2)), r, 0.0)
    with pytest.raises(ValueError):
        simulate(np.zeros((2, 3)), np.zeros((2, 2)), 0.0)
    with pytest.raises(ValueError):
        simulate(np.zeros((2, 2)), np.zeros((2, 2)), -1e-4)


# ---------------- stats ----------------

def test_rank_ic_oracles_and_monotone_invariance():
    x = np.arange(10.0)[None, :]
    assert rank_ic(x, x)[0] == pytest.approx(1.0)
    assert rank_ic(x, -x)[0] == pytest.approx(-1.0)
    rng = np.random.default_rng(0)
    p, t = rng.normal(size=(50, 30)), rng.normal(size=(50, 30))
    np.testing.assert_allclose(rank_ic(p, t), rank_ic(np.exp(3 * p), t ** 3))
    p[0, :27] = np.nan
    assert np.isnan(rank_ic(p, t)[0])


def test_bootstrap_indices_structure():
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(1000, 10, rng)
    assert idx.min() >= 0 and idx.max() < 1000
    continues = np.mean(np.diff(idx) % 1000 == 1)
    assert 0.85 < continues < 0.95  # P(continue block) = 1 - 1/10


def test_bootstrap_ci_coverage_iid():
    rng = np.random.default_rng(42)
    hits = 0
    n_sim = 200
    for i in range(n_sim):
        x = rng.normal(0.3, 1.0, 400)
        _, lo, hi = bootstrap_mean_ci(x, mean_block=5, n_boot=500, seed=i)
        hits += lo <= 0.3 <= hi
    # nominal 95%; percentile block bootstrap slightly under-covers in finite samples.
    # Binomial SE at 0.95 with 200 sims is ~0.015, so [0.89, 0.99] is a ~4-SE band.
    assert 0.89 <= hits / n_sim <= 0.99


def test_block_bootstrap_widens_for_autocorrelated_series():
    rng = np.random.default_rng(3)
    e = rng.normal(size=600)
    x = np.empty(600); x[0] = e[0]
    for t in range(1, 600):
        x[t] = 0.8 * x[t - 1] + e[t]
    _, lo1, hi1 = bootstrap_mean_ci(x, mean_block=1, n_boot=400)
    _, lo2, hi2 = bootstrap_mean_ci(x, mean_block=30, n_boot=400)
    assert (hi2 - lo2) > 1.8 * (hi1 - lo1)  # theory: sqrt((1+.8)/(1-.8)) = 3x


def test_bootstrap_ci_coverage_ar1():
    """Coverage on DEPENDENT data (review finding: coverage was only measured for iid)."""
    rng = np.random.default_rng(7)
    phi, n, hits, n_sim = 0.5, 500, 0, 150
    for i in range(n_sim):
        e = rng.normal(size=n + 50)
        x = np.empty(n + 50); x[0] = e[0]
        for t_ in range(1, n + 50):
            x[t_] = phi * x[t_ - 1] + e[t_]
        _, lo, hi = bootstrap_mean_ci(x[50:], mean_block=20, n_boot=400, seed=i)
        hits += lo <= 0.0 <= hi
    assert 0.85 <= hits / n_sim <= 0.99


def test_sharpe_oracles():
    r = np.array([0.01, -0.01, 0.02, 0.0])
    # mean 0.005, sample sd = sqrt(((.005)^2+(.015)^2+(.015)^2+(.005)^2)/3) = sqrt(0.0005/3)
    assert sharpe(r, 1) == pytest.approx(0.005 / np.sqrt(0.0005 / 3))
    assert sharpe_se_iid(0.0, 1.0) == pytest.approx(1.0)
    assert sharpe_se_iid(0.0, 4.0) == pytest.approx(0.5)
    assert sharpe_se_iid(1.0, 1.0, 252) == pytest.approx(np.sqrt(1 + 1 / 504))


# ---------------- infrastructure ----------------

def test_holdout_guard():
    ok = pl.DataFrame({"ts_utc": [dt.datetime(2026, 7, 10, 3, 0, tzinfo=dt.UTC)]})  # 7/9 23:00 ET
    io.assert_no_holdout(ok)
    bad = pl.DataFrame({"ts_utc": [dt.datetime(2026, 7, 10, 14, 0, tzinfo=dt.UTC)]})
    with pytest.raises(io.HoldoutAccessError):
        io.assert_no_holdout(bad)


def test_holdout_locked_without_approval(tmp_path):
    with pytest.raises(io.HoldoutAccessError):
        io.load_holdout(unlock_file=tmp_path / "nope.txt")
    f = tmp_path / "x.txt"; f.write_text("please")
    with pytest.raises(io.HoldoutAccessError):
        io.load_holdout(unlock_file=f)


def test_record_run(tmp_path):
    trials = tmp_path / "TRIALS.csv"
    trials.write_text(",".join(tracking.TRIAL_FIELDS) + "\n")
    path = tracking.record_run("T", {"a": 1}, {"ic": 0.01}, {"trial_id": "T-1", "model": "ridge", "value": 0.01},
                               runs_dir=tmp_path / "runs", trials_path=trials)
    rec = json.loads(path.read_text())
    assert rec["config_hash"] == tracking.config_hash({"a": 1}) and rec["metrics"] == {"ic": 0.01}
    rows = pl.read_csv(trials)
    assert rows.height == 1 and rows["model"][0] == "ridge"
