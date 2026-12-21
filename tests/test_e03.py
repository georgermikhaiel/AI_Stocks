"""E03 prerequisites 3-5: loss, baselines, smearing, HAR, design causality, the runner end to end on synthetic data
(real and smoke mode), and each validity control shown to fail when its failure condition is planted."""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest

from aistocks.e03 import (VolData, build_vol_design, ewma, fit_har, paired_bootstrap, paired_median, permute_finite, qlike,
                          risk_targeting_rmse, smear)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_e03  # noqa: E402

SYMS = ["SPY", "QQQ", "XLF", "AAPL", "MSFT", "JPM"]
FAST = dict(initial=150, step=90, ridge_alphas=(1.0, 100.0), hgb_grid=({"min_samples_leaf": 50},),
            hgb_stages=(20, 40), n_boot=400)


def weekdays(n, start=dt.date(2021, 1, 4)):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def synth_vol(S=420, seed=0) -> VolData:
    """Log RV² = asset level + persistent common factor + persistent idiosyncratic part + noise. Returns are normal
    with that variance, so volatility is predictable and HAR should beat the random walk."""
    rng = np.random.default_rng(seed)
    A = len(SYMS)
    lvl = np.log(np.linspace(0.8e-4, 3e-4, A))
    f = np.zeros(S); e = np.zeros((S, A))
    for d in range(1, S):
        f[d] = 0.97 * f[d - 1] + rng.normal(0, 0.15)
        e[d] = 0.9 * e[d - 1] + rng.normal(0, 0.15, A)
    lv = lvl + f[:, None] + e
    rv2 = np.exp(lv + rng.normal(0, 0.35, (S, A)))
    sd = np.sqrt(np.exp(lv))
    intraday = rng.normal(0, 1, (S, A)) * sd
    overnight = rng.normal(0, 0.4, (S, A)) * sd
    oo = np.full((S, A), np.nan)
    oo[:-2] = (rng.normal(0, 1, (S, A)) * sd * 1.15)[1:-1]
    macro = (rng.random(S) < 0.05).astype(np.float32)
    rv2[rng.random((S, A)) < 0.01] = np.nan  # a few missing sessions
    return VolData(weekdays(S), list(SYMS), rv2, overnight, intraday, overnight + intraday, rng.normal(0, 0.3, (S, A)),
                   oo, np.zeros(S, bool), macro, np.zeros(S, np.float32))


@pytest.fixture(scope="module")
def vol():
    return synth_vol()


@pytest.fixture(scope="module")
def real_run(vol):
    return run_e03.run(vol, **FAST)


@pytest.fixture(scope="module")
def smoke_run(vol):
    return run_e03.run(vol, smoke=True, seed=7, **FAST)


# ------------------------------------------------------------------ components

def test_qlike_zero_at_truth_and_minimised_by_conditional_mean():
    assert qlike(np.array([2.0]), np.array([2.0]))[0] == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    tv = np.exp(rng.normal(0, 0.8, 200_000))  # noisy proxy of a variance with mean exp(0.32)
    grid = np.linspace(0.5, 2.5, 201)
    best = grid[np.argmin([qlike(tv, np.full_like(tv, g)).mean() for g in grid])]
    assert best == pytest.approx(tv.mean(), abs=0.02)


def test_smearing_makes_variance_forecast_unbiased():
    rng = np.random.default_rng(1)
    x = rng.normal(size=50_000)
    y = 0.5 + 0.8 * x + rng.normal(0, 0.7, x.size)
    beta = np.polyfit(x, y, 1)
    pred = np.polyval(beta, x)
    assert np.mean(np.exp(pred)) < 0.85 * np.mean(np.exp(y))  # naive exp() under-predicts the variance
    assert np.mean(np.exp(pred) * smear(y - pred)) == pytest.approx(np.mean(np.exp(y)), rel=0.01)


def test_ewma_matches_loop_and_carries_missing():
    rng = np.random.default_rng(2)
    x = np.exp(rng.normal(size=(60, 3)))
    x[0, 1] = np.nan; x[10, 0] = np.nan; x[11, 0] = np.nan
    out = ewma(x, 0.94)
    for a in range(3):
        cur = np.nan
        for d in range(60):
            if np.isfinite(x[d, a]):
                cur = x[d, a] if np.isnan(cur) else 0.94 * cur + 0.06 * x[d, a]
            assert out[d, a] == pytest.approx(cur, nan_ok=True)


def test_fit_har_recovers_coefficients_per_asset():
    rng = np.random.default_rng(3)
    N = 4000
    X = rng.normal(size=(N, 3))
    a = np.repeat([0, 1], N // 2)
    b = np.array([[0.1, 0.4, 0.3, 0.2], [-0.2, 0.2, 0.5, 0.1]])
    y = b[a, 0] + (X * b[a, 1:]).sum(1) + rng.normal(0, 0.3, N)
    fit = np.arange(N) % 4 != 0
    F = fit_har(X, y, a, fit, ~fit, True, 2)
    ref = np.exp(b[a, 0] + (X * b[a, 1:]).sum(1)) * np.exp(0.3 ** 2 / 2)
    rel = np.abs(F[~fit] / ref[~fit] - 1)
    assert rel.mean() < 0.02 and rel.max() < 0.1
    assert np.isnan(F[fit]).all()


def test_design_uses_only_sessions_up_to_d(vol):
    D0 = build_vol_design(vol)
    d = 300
    bumped = VolData(**{**vol.__dict__})
    for k in ("rv2", "overnight", "intraday", "ret_1d", "relvol"):
        arr = getattr(vol, k).copy()
        arr[d + 1:] *= 3.7
        setattr(bumped, k, arr)
    D1 = build_vol_design(bumped)
    past = D0.s <= d
    assert np.array_equal(D0.X[past], D1.X[past], equal_nan=True)
    assert not np.array_equal(D0.X[~past], D1.X[~past], equal_nan=True)


def test_permute_finite_keeps_values_and_missing_positions():
    x = np.array([1.0, np.nan, 3.0, 4.0, np.nan, 6.0])
    p = permute_finite(x, np.random.default_rng(0))
    assert np.array_equal(np.isnan(p), np.isnan(x))
    assert sorted(p[np.isfinite(p)]) == [1.0, 3.0, 4.0, 6.0]


def test_paired_bootstrap_relative_improvement():
    rng = np.random.default_rng(4)
    z = 1 + rng.random(300)
    r = paired_bootstrap(0.9 * z, z, n_boot=300)
    assert r["rel_improvement"] == pytest.approx(0.1)
    assert r["rel_lo"] == pytest.approx(0.1) and r["diff_hi"] < 0


def test_paired_median_ignores_a_few_shock_sessions():
    rng = np.random.default_rng(6)
    z = 1 + rng.random(500)
    x = 0.95 * z  # 5% better on every session ...
    x[:5] = z[:5] * 20  # ... except five shock sessions where it is far worse
    med = paired_median(x, z, n_boot=500)
    mean = paired_bootstrap(x, z, n_boot=500)
    assert med["median_rel"] == pytest.approx(0.05) and med["median_lo"] > 0 and med["p"] < 0.01
    assert med["win_rate"] == pytest.approx(0.99)
    assert mean["rel_improvement"] < 0  # the mean is dominated by the shocks


def test_paired_median_is_null_when_models_are_exchangeable():
    rng = np.random.default_rng(7)
    z = 1 + rng.random(600)
    x = z * np.exp(rng.normal(0, 0.1, 600))
    assert paired_median(x, z, n_boot=500)["median_lo"] < 0 < paired_median(x, z, n_boot=500)["median_hi"]


def test_risk_targeting_perfect_forecast_is_close_to_target():
    rng = np.random.default_rng(5)
    n = 2000
    month = np.arange(n) // 21
    sig = np.exp(rng.normal(-4.5, 0.5, month.max() + 1))[month]  # volatility regimes persist within a month
    w_ret = (0.10 / np.sqrt(252) / sig) * rng.normal(0, 1, n) * sig
    good = risk_targeting_rmse(w_ret, month)
    bad = risk_targeting_rmse(w_ret * sig / sig.mean(), month)  # constant sizing ignores the volatility forecast
    assert good < 0.25 < bad


# ------------------------------------------------------------------ runner end to end

def test_real_mode_on_synthetic_data_is_valid_and_har_beats_rw(real_run):
    out, F, Y = real_run
    v = out["validity"]
    assert v["run_valid"], v
    ref = {(r["model"], r["horizon"]): r for r in out["table"]}
    assert ref[("rw", 1)]["vs_har"]["diff_lo"] > 0
    assert {r["horizon"] for r in out["table"]} == {1, 5}
    assert all("p_holm" in ref[(m, H)] for m in ("ridge", "hgb") for H in (1, 5))
    assert all("primary_median_vs_har" in ref[(m, H)] for m in ("ridge", "hgb") for H in (1, 5))


def test_every_model_is_scored_on_the_same_rows(real_run):
    out, F, Y = real_run
    for H in (1, 5):
        n = {r["model"]: r["n_rows"] for r in out["table"] if r["horizon"] == H and r["model"] in run_e03.MODELS}
        assert len(set(n.values())) == 1 and next(iter(n.values())) > 0


def test_forecasts_exist_only_on_test_sessions(real_run, vol):
    out, F, Y = real_run
    D = build_vol_design(vol)
    first_test = FAST["initial"]
    for (m, H), f in F.items():
        assert np.isnan(f[D.s < first_test]).all(), (m, H)


def test_smoke_mode_passes_its_applicable_controls_and_finds_nothing(smoke_run):
    out, F, Y = smoke_run
    v = out["validity"]
    assert v["positive_har_beats_rw"] is None and v["shift_rel_gt_min"] is None
    assert v["planted_rel_gt_min"] and v["canary_ridge_not_better_than_constant"] and v["canary_hgb_not_better_than_constant"]
    cal = {c["model"]: c["all"] for c in out["calibration"]}
    assert cal["har"]["n"] > 0


# ------------------------------------------------------------------ each control can fail

def test_positive_control_fails_when_target_timing_is_wrong(vol):
    with np.errstate(divide="ignore", invalid="ignore"):
        wrong = {1: np.log(vol.rv2).ravel(), 5: np.log(vol.rv2).ravel()}  # "target" = session d itself
    out, _, _ = run_e03.run(vol, targets=wrong, **FAST)
    assert out["validity"]["positive_har_beats_rw"] is False and not out["validity"]["run_valid"]


def test_planted_control_fails_when_planted_input_is_noise(vol):
    out, _, _ = run_e03.run(vol, planted_noise_scale=100.0, horizons=(1,), **FAST)
    assert out["validity"]["planted_rel_gt_min"] is False


def test_canary_fails_when_targets_are_not_shuffled(vol):
    out, _, _ = run_e03.run(vol, canary_permute=False, horizons=(1,), **FAST)
    assert not (out["validity"]["canary_ridge_not_better_than_constant"]
                and out["validity"]["canary_hgb_not_better_than_constant"])


def test_shift_control_fails_without_look_ahead(vol):
    out, _, _ = run_e03.run(vol, shift_k=0, horizons=(1,), **FAST)
    assert out["validity"]["shift_rel_gt_min"] is False
