"""E02 prerequisites: daily bars, dividend-aware features and labels, staggered tranches, embargo, model selection,
bootstrap p-values, leakage controls, and an end-to-end synthetic run of the E02 runner."""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from aistocks import config
from aistocks.daily import DailyBars, build_daily, daily_features, forward_label, open_to_open_simple
from aistocks.e01 import Standardizer, bootstrap_test, fit_hgb, fit_ridge, ic_by_session
from aistocks.e02 import (DailyDesign, build_daily_design, event_flags_next, positive_control_feature,
                          shifted_reversal, strategy_daily, tranche_weights)
from aistocks.walkforward import expanding_folds

from conftest import synth_long

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_e02  # noqa: E402


def make_bars(open_, close, div=None, split_ex=None, dv=None, rv=None) -> DailyBars:
    open_, close = np.asarray(open_, float), np.asarray(close, float)
    S, A = close.shape
    return DailyBars(
        dates=[dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(S)], symbols=[f"S{i}" for i in range(A)],
        open=open_, open_slot=np.zeros((S, A), int), close=close, close_stale_min=np.zeros((S, A)),
        dollar_volume=np.full((S, A), 1e6) if dv is None else dv, rv=np.full((S, A), 0.01) if rv is None else rv,
        div=np.zeros((S, A)) if div is None else div, split_ex=np.zeros((S, A), bool) if split_ex is None else split_ex)


# ------------------------------------------------------------------ daily bars from the 1-minute panel

def test_daily_bars_oracle(panel_full, early_close_sessions, syms):
    S, A = len(early_close_sessions), len(syms)
    b = build_daily(panel_full, np.zeros((S, A)), np.zeros((S, A), bool))
    df = synth_long(early_close_sessions, syms, seed=1)
    loc = pl.col("ts_utc").dt.convert_time_zone(config.TZ)
    df = df.with_columns(loc.dt.date().alias("d"), (loc.dt.hour().cast(pl.Int32) * 60 + loc.dt.minute()).alias("m"))
    for i, sess in enumerate(early_close_sessions):
        reg = df.filter((pl.col("d") == sess.date) & (pl.col("m") >= 570) & (pl.col("m") < sess.close_min)).sort("ts_utc")
        for j, s in enumerate(syms):
            g = reg.filter(pl.col("symbol") == s)
            assert b.open[i, j] == pytest.approx(g["open"][0])
            assert b.close[i, j] == pytest.approx(g["close"][-1])
            assert b.dollar_volume[i, j] == pytest.approx((g["close"] * g["volume"]).sum())
            assert b.rv[i, j] == pytest.approx(np.sqrt((np.diff(np.log(g["close"].to_numpy())) ** 2).sum()))
    assert b.close_stale_min.max() == 0


def test_late_first_print_is_not_an_opening_fill(panel_gappy, early_close_sessions, syms):
    S, A = len(early_close_sessions), len(syms)
    b = build_daily(panel_gappy, np.zeros((S, A)), np.zeros((S, A), bool))
    assert np.array_equal(np.isfinite(b.open), b.open_slot <= 5)


# ------------------------------------------------------------------ dividends in features and labels

EX = 5


def flat_with_dividend(S=12, A=3, px=100.0, dvd=1.0):
    """Prices flat at 100; asset 0 goes ex-dividend at session EX: opens and closes at 99. Total return is zero
    everywhere iff the dividend is counted exactly once."""
    o = np.full((S, A), px); c = np.full((S, A), px)
    o[EX:, 0] -= dvd; c[EX:, 0] -= dvd
    div = np.zeros((S, A)); div[EX, 0] = dvd
    return make_bars(o, c, div)


def test_features_add_dividend_to_overnight_and_close_to_close_only():
    b = flat_with_dividend()
    f = daily_features(b)
    assert f["ret_1d"][EX, 0] == pytest.approx(0.0)  # carried from the previous close: entitled
    assert f["overnight"][EX, 0] == pytest.approx(0.0)
    assert f["intraday"][EX, 0] == pytest.approx(0.0)  # opened at the ex-date open: not entitled (and nothing to add)
    assert np.allclose(f["ret_5d"][10, 0], 0.0) and np.allclose(f["ret_20d"][~np.isnan(f["ret_20d"])], 0.0)


def test_label_carried_into_ex_date_vs_opened_at_ex_open():
    b = flat_with_dividend()
    for H in (1, 5):
        lab = forward_label(b, H)
        assert np.allclose(lab[: 12 - 1 - H], 0.0)  # no double count, no omission, for every entry date
    raw = make_bars(b.open, b.close)  # same prices, dividend ignored
    lab_raw = forward_label(raw, 1)
    assert lab_raw[EX - 2, 0] == pytest.approx(np.log(99 / 100))  # entry open EX-1, exit open EX: dividend missed
    assert lab_raw[EX - 1, 0] == pytest.approx(0.0)  # entry at the ex-date open: nothing to miss
    b2 = make_bars(b.open, b.close + 0.5, b.div)  # make the ex-date session move intraday
    assert forward_label(b2, 1)[EX - 1, 0] == pytest.approx(0.0)  # opened at ex open, exit next open: no cash


def test_short_across_ex_date_pays_dividend_in_portfolio():
    b = flat_with_dividend(S=12, A=3)
    S, A = b.shape
    D = build_daily_design(b, None, market="S1", horizons=(1,))
    score = np.zeros(len(D.s)); score[D.a == 0] = -1.0; score[D.a == 2] = 1.0  # short asset 0, long asset 2
    net, be, turn, missing = strategy_daily(score, D, b, 1, np.arange(S - 2), cost_rates=())
    assert np.allclose(net[0.0], 0.0)  # short gains the 1.0 drop but owes the 1.0 dividend
    assert missing == 0
    R = open_to_open_simple(b)
    assert R[EX - 2, 0] == pytest.approx(0.0)  # holding period open EX-1 -> open EX includes the dividend


def test_daily_chain_and_multi_day_label_agree_on_dividend_count():
    rng = np.random.default_rng(0)
    S, A = 40, 4
    o = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (S, A)), axis=0)); c = o * np.exp(rng.normal(0, 0.005, (S, A)))
    div = np.zeros((S, A)); div[[7, 19, 31], 1] = 0.8
    b, b0 = make_bars(o, c, div), make_bars(o, c)
    for H in (1, 5):
        extra = forward_label(b, H) - forward_label(b0, H)  # contribution of dividends to each label
        d = np.arange(S - 1 - H)
        n_ex = np.array([[np.sum(div[dd + 2: dd + 2 + H, a] > 0) for a in range(A)] for dd in d])
        assert np.all((extra[d] > 0) == (n_ex > 0))  # positive iff an ex-date lies in (entry, exit]


# ------------------------------------------------------------------ causality

def test_features_and_labels_are_causal():
    rng = np.random.default_rng(1)
    S, A = 60, 5
    o = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (S, A)), axis=0)); c = o * 1.001
    b = make_bars(o, c, dv=rng.uniform(1e6, 2e6, (S, A)), rv=rng.uniform(0.005, 0.02, (S, A)))
    f0, l0 = daily_features(b), forward_label(b, 5)
    d = 37
    p = make_bars(o.copy(), c.copy(), dv=b.dollar_volume.copy(), rv=b.rv.copy())
    for arr in (p.open, p.close, p.dollar_volume, p.rv):
        arr[d + 1:] *= rng.uniform(0.5, 1.5, arr[d + 1:].shape)
    p.div[d + 1:] = 0.3
    f1 = daily_features(p)
    for k in f0:
        np.testing.assert_array_equal(f0[k][: d + 1], f1[k][: d + 1], err_msg=k)
    q = make_bars(o.copy(), c.copy())
    q.open[: d + 1] *= 1.3; q.close[: d + 1] *= 0.7  # labels at decision d use opens d+1.. only
    np.testing.assert_allclose(forward_label(q, 5)[d], l0[d])


def test_relvol_masked_when_baseline_spans_a_split():
    S, A = 80, 2
    split = np.zeros((S, A), bool); split[30, 0] = True
    b = make_bars(np.full((S, A), 100.0), np.full((S, A), 100.0), split_ex=split)
    rv = daily_features(b)["relvol"]
    assert np.all(np.isnan(rv[30:51, 0])) and np.isfinite(rv[29, 0]) and np.isfinite(rv[51, 0])
    assert np.all(np.isfinite(rv[21:, 1]))


def test_price_scale_invariance():
    rng = np.random.default_rng(2)
    S, A = 50, 4
    o = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (S, A)), axis=0)); c = o * 1.002
    div = np.zeros((S, A)); div[10, 2] = 0.5
    b = make_bars(o, c, div)
    k = np.array([1.0, 3.0, 0.1, 7.0])
    b2 = make_bars(o * k, c * k, div * k)
    for key, v in daily_features(b).items():
        if key != "relvol":
            np.testing.assert_allclose(v, daily_features(b2)[key], equal_nan=True, err_msg=key)
    np.testing.assert_allclose(forward_label(b, 5), forward_label(b2, 5), equal_nan=True)


# ------------------------------------------------------------------ walk-forward embargo for multi-day labels

@pytest.mark.parametrize("H", [1, 5])
def test_embargo_keeps_label_windows_before_later_decisions(H):
    for f in run_e02.folds_for(819, H):  # the folds the runner actually uses
        # a label at decision d is realised at open_{d+1+H}; it must be known before the close of the next block's
        # first decision, and label windows must not overlap
        assert f.train.max() + 1 + H < f.val.min()
        assert f.val.max() + 1 + H < f.test.min() + 1


# ------------------------------------------------------------------ tranches

def test_tranche_weights_structure_and_causality():
    rng = np.random.default_rng(3)
    S, A, H = 30, 9, 5
    s, a = np.repeat(np.arange(S), A), np.tile(np.arange(A), S)
    sc = rng.normal(size=S * A)
    W = tranche_weights(sc, s, a, np.ones(S * A, bool), S, A, H)
    assert np.allclose(np.abs(W[H - 1:]).sum(axis=1) <= 1 + 1e-12, True)
    assert np.allclose(W.sum(axis=1), 0.0)  # dollar neutral
    W1 = tranche_weights(sc, s, a, np.ones(S * A, bool), S, A, 1)
    assert np.allclose(np.abs(W1).sum(axis=1), 1.0)
    sc2 = sc.copy(); sc2[s > 17] = rng.normal(size=(s > 17).sum())
    W2 = tranche_weights(sc2, s, a, np.ones(S * A, bool), S, A, H)
    np.testing.assert_array_equal(W[:18], W2[:18])
    # each decision's weights persist for exactly H periods
    single = np.where(s == 10, sc, np.nan)
    Ws = tranche_weights(single, s, a, np.ones(S * A, bool), S, A, H)
    assert np.flatnonzero(np.abs(Ws).sum(axis=1) > 0).tolist() == list(range(10, 10 + H))


# ------------------------------------------------------------------ model selection uses validation only; refit on train+val

def _toy_xy(n, rng):
    X = rng.normal(size=(n, 4)); y = X[:, 0] * 0.3 + rng.normal(size=n)
    return X, y


def test_fit_ridge_selects_on_validation_and_refits_on_train_plus_val():
    rng = np.random.default_rng(4)
    Xtr, ytr = _toy_xy(600, rng); Xva, yva = _toy_xy(300, rng)
    t, a = np.repeat(np.arange(30), 10), np.tile(np.arange(10), 30)
    pred, sel = fit_ridge(Xtr, ytr, Xva, yva, (t, a), 10, alphas=(0.1, 1e3, 1e6))
    assert sel.val_ic == max(v for _, v in sel.tried) and len(sel.tried) == 3
    sc = Standardizer().fit(np.vstack([Xtr, Xva]))
    manual = Ridge(alpha=sel.params["alpha"]).fit(sc.transform(np.vstack([Xtr, Xva])), np.concatenate([ytr, yva]))
    Xte = rng.normal(size=(50, 4))
    np.testing.assert_allclose(pred(Xte), manual.predict(sc.transform(Xte)))
    # validation labels that reward the opposite sign push selection to the heaviest shrinkage
    _, sel2 = fit_ridge(Xtr, ytr, Xva, -Xva[:, 0], (t, a), 10, alphas=(0.1, 1e3, 1e6))
    assert sel2.params["alpha"] == 1e6


def test_fit_hgb_refits_on_train_plus_val_with_selected_stage():
    rng = np.random.default_rng(5)
    Xtr, ytr = _toy_xy(800, rng); Xva, yva = _toy_xy(300, rng)
    t, a = np.repeat(np.arange(30), 10), np.tile(np.arange(10), 30)
    grid, common = ({"max_leaf_nodes": 7, "min_samples_leaf": 50},), {"learning_rate": 0.1, "max_iter": 40, "early_stopping": False}
    pred, sel = fit_hgb(Xtr, ytr, Xva, yva, (t, a), 10, classifier=False, grid=grid, common=common, stages_kept=(10, 40))
    manual = HistGradientBoostingRegressor(**{**common, **sel.params}, random_state=0).fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    Xte = rng.normal(size=(50, 4))
    np.testing.assert_allclose(pred(Xte), manual.predict(Xte))


def test_e01_default_grids_unchanged():
    import inspect
    from aistocks import e01
    assert inspect.signature(fit_ridge).parameters["alphas"].default == (0.1, 1.0, 10.0, 100.0, 1e3, 1e4)
    assert inspect.signature(fit_hgb).parameters["grid"].default == e01.HGB_GRID
    assert e01.HGB_STAGES == (50, 100, 150, 200, 300) and e01.HGB_COMMON["max_iter"] == 300


# ------------------------------------------------------------------ bootstrap p-values

def test_bootstrap_p_value_known_cases():
    rng = np.random.default_rng(6)
    m, lo, hi, p = bootstrap_test(1.0 + 0.1 * rng.normal(size=400))
    assert p == 1 / 2000 and lo > 0.9 and hi < 1.1  # overwhelming effect -> resolution floor
    x = rng.normal(size=400)
    assert bootstrap_test(x)[3] == pytest.approx(bootstrap_test(-x)[3])  # two-sided and symmetric
    ps = np.array([bootstrap_test(np.random.default_rng(100 + i).normal(size=250), n_boot=500)[3] for i in range(60)])
    assert 0.0 <= (ps < 0.05).mean() <= 0.15  # nominal 5% under the null (loose bound for 60 draws)
    assert 0.3 < np.median(ps) < 0.7


# ------------------------------------------------------------------ leakage controls

def _synthetic_bars(S=160, A=12, seed=7, reversal=0.0):
    rng = np.random.default_rng(seed)
    o = np.empty((S, A)); c = np.empty((S, A)); o[0] = 100; c[0] = 100
    prev = np.zeros(A)
    for d in range(1, S):
        on = rng.normal(0, 0.004, A)
        o[d] = c[d - 1] * np.exp(on)
        intr = rng.normal(0, 0.01, A) - reversal * prev  # reversal after the open: capturable by a next-open entry
        c[d] = o[d] * np.exp(intr)
        prev = on + intr
    return make_bars(o, c, dv=rng.uniform(1e6, 2e6, (S, A)), rv=rng.uniform(0.005, 0.02, (S, A)))


def test_positive_control_detects_leak_and_shift_control_moves_ic():
    b = _synthetic_bars()
    D = build_daily_design(b, None, market="S0", horizons=(1,))
    y = D.labels[1]
    ok = np.isfinite(y)
    leak = positive_control_feature(y, np.random.default_rng(0))
    _, ic = ic_by_session(leak[ok], y[ok], D.s[ok], D.a[ok], D.s[ok], 12)
    assert np.nanmean(ic) > 0.5
    rev = -D.X[:, D.names.index("ret_1d")]
    sh = shifted_reversal(b, D)
    ok2 = ok & np.isfinite(sh) & np.isfinite(rev)
    _, ic_rev = ic_by_session(rev[ok2], y[ok2], D.s[ok2], D.a[ok2], D.s[ok2], 12)
    _, ic_sh = ic_by_session(sh[ok2], y[ok2], D.s[ok2], D.a[ok2], D.s[ok2], 12)
    assert abs(np.nanmean(ic_sh) - np.nanmean(ic_rev)) > 0.2  # future information is visible to the control


def test_event_flags_refer_to_next_session():
    dates = [dt.date(2024, 1, 2), dt.date(2024, 1, 3), dt.date(2024, 1, 4)]
    ev = pl.DataFrame({"date": [dt.date(2024, 1, 3), dt.date(2024, 1, 4)], "time_et": ["14:00", "08:30"], "event": ["FOMC", "CPI"]})
    f = event_flags_next(dates, ev)
    assert f["fomc_next"].tolist() == [1, 0, 0] and f["macro_next"].tolist() == [0, 1, 0]


# ------------------------------------------------------------------ end-to-end runner on synthetic data

FAST = dict(initial=80, step=40, val_frac=0.25, ridge_alphas=(1.0, 100.0), hgb_grid=({"max_leaf_nodes": 7, "min_samples_leaf": 30},),
            hgb_common={"learning_rate": 0.1, "max_iter": 20, "early_stopping": False}, hgb_stages=(10, 20))


@pytest.fixture(scope="module")
def synthetic_run():
    b = _synthetic_bars(S=160, A=12, reversal=0.6)
    D = build_daily_design(b, None, market="S0")
    return b, D, run_e02.run(b, D, hindsight=("S1",), **FAST)


def test_runner_outputs_and_same_rows(synthetic_run):
    b, D, (out, scores, test_sessions) = synthetic_run
    res = {(r["model"], r["horizon"]): r for r in out["results"]}
    for H in (1, 5):
        n = {res[(m, H)]["n_rows"] for m in run_e02.MODELS}
        assert len(n) == 1  # every primary model evaluated on identical rows
        for m in run_e02.MODELS:
            sc = scores[(m, H)]
            assert np.all(np.isnan(sc[~np.isin(D.s, test_sessions[H])]))  # scores only on test sessions
        assert res[("reversal_1d", H)]["ic_mean"] > 0  # planted overnight reversal is found
    assert set(out["validity"]) >= {"canary_ridge_ci_includes_0", "positive_control_ic_gt_min", "shift_control_changes_ic", "run_valid"}
    assert out["validity"]["positive_control_ic_gt_min"] and out["validity"]["shift_control_changes_ic"]
    assert sum(r["p_holm"] is not None for r in out["results"]) == 8


def test_runner_smoke_mode_destroys_signal(synthetic_run):
    b, D, _ = synthetic_run
    out, _, _ = run_e02.run(b, D, smoke=True, hindsight=("S1",), **FAST)
    res = {(r["model"], r["horizon"]): r for r in out["results"]}
    assert res[("reversal_1d", 1)]["ic_lo"] <= 0 <= res[("reversal_1d", 1)]["ic_hi"]


# ------------------------------------------------------------------ smoke mode reveals nothing; end-of-sample handling

def test_closable_sessions_and_no_missing_period_returns(synthetic_run):
    from aistocks.e02 import closable_sessions
    assert closable_sessions(np.array([5, 3, 7, 8, 9]), 10).tolist() == [3, 5, 7]
    _, _, (out, _, _) = synthetic_run
    for r in out["results"]:
        if r["model"] in run_e02.MODELS:
            assert r["missing_period_returns"] == 0


def test_strategy_uses_supplied_returns():
    b = _synthetic_bars(S=60, A=9)
    D = build_daily_design(b, None, market="S0", horizons=(1,))
    sc = -D.X[:, D.names.index("ret_1d")]
    sess = np.arange(25, 57)
    real = strategy_daily(sc, D, b, 1, sess, cost_rates=())[0][0.0]
    fake = np.full(b.shape, 0.001)
    net = strategy_daily(sc, D, b, 1, sess, cost_rates=(), returns=fake)[0][0.0]
    assert np.allclose(net, 0.0)  # dollar-neutral book on identical returns earns exactly nothing
    assert not np.allclose(real, 0.0)


def test_smoke_permutes_portfolio_returns_and_marks_shift_control_na(synthetic_run):
    b, D, (out_real, _, _) = synthetic_run
    out, _, _ = run_e02.run(b, D, smoke=True, hindsight=("S1",), **FAST)
    assert out["validity"]["shift_control_changes_ic"] is None
    assert out["validity"]["run_valid"] is True
    real = {(r["model"], r["horizon"]): r for r in out_real["results"]}
    smk = {(r["model"], r["horizon"]): r for r in out["results"]}
    # the planted reversal pays in the real run; with permuted returns the label-free rule's economics must change
    assert real[("reversal_1d", 1)]["sharpe_0bp"] > 2
    assert smk[("reversal_1d", 1)]["sharpe_0bp"] != pytest.approx(real[("reversal_1d", 1)]["sharpe_0bp"])
    assert abs(smk[("reversal_1d", 1)]["sharpe_0bp"]) < real[("reversal_1d", 1)]["sharpe_0bp"]


# ------------------------------------------------------------------ mechanical report

def test_report_valid_and_invalid_branches(synthetic_run):
    import copy
    import e02_report
    _, _, (out, _, _) = synthetic_run
    valid = copy.deepcopy(out); valid["validity"] = {k: (True if k != "shift_control_changes_ic" else True) for k in out["validity"]}
    md = e02_report.build(valid, "synthetic.json")
    for section in ("## 1. Validity gate", "## 2. Primary test", "## 3. Economics", "## 6. Comparison with the frozen success criteria",
                    "Decision mapping (pre-registered)", "exploratory"):
        assert section in md
    invalid = copy.deepcopy(out); invalid["validity"]["canary_hgb_ci_includes_0"] = False; invalid["validity"]["run_valid"] = False
    md2 = e02_report.build(invalid, "synthetic.json")
    assert "INVALID" in md2 and "## 2. Primary test" not in md2
