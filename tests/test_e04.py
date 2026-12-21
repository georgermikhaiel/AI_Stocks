"""E04 prerequisites: event inputs, HAR-X estimators, the runner end to end on synthetic data (real and smoke mode), and
each validity control shown to fail when its failure condition is planted."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from aistocks.e03 import VolData, build_vol_design
from aistocks.e04 import event_inputs, fit_harx, fit_harx_asset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_e03  # noqa: E402
import run_e04  # noqa: E402
from test_e03 import FAST, synth_vol  # noqa: E402

E04_FAST = dict(initial=FAST["initial"], step=FAST["step"], n_boot=400)
STOCKS = (3, 4, 5)  # AAPL, MSFT, JPM in test_e03.SYMS
JUMP = 1.2  # log-variance jump on earnings sessions


def with_earnings(v: VolData, seed=0, decoy=False) -> VolData:
    """Quarterly earnings for the single stocks: RV² jumps on the event session. With decoy=True the flags point at
    other sessions that have no jump (the event input is then uninformative)."""
    rng = np.random.default_rng(seed)
    S, A = v.shape
    rv2, flags = v.rv2.copy(), np.zeros((S, A), np.float32)
    for j in STOCKS:
        days = np.arange(int(rng.integers(20, 60)), S - 1, 63)
        rv2[days, j] *= np.exp(JUMP)
        flag_days = days + 25 if decoy else days
        flag_days = flag_days[(flag_days >= 1) & (flag_days < S)]
        flags[flag_days - 1, j] = 1.0  # flag at decision d names session d+1
    return VolData(**{**v.__dict__, "rv2": rv2, "earnings_next": flags})


def e03_arrays(v):
    out, F, Y = run_e03.run(v, **FAST)
    e03 = {f"target_{H}": Y[H] for H in (1, 5)} | {f"F_{m}_{H}": F[(m, H)] for (m, H) in F}
    ref = next(r["primary_median_vs_har"]["median_rel"] for r in out["table"] if r["model"] == "ridge" and r["horizon"] == 1)
    return e03, ref


@pytest.fixture(scope="module")
def vol():
    return with_earnings(synth_vol())


@pytest.fixture(scope="module")
def e03(vol):
    return e03_arrays(vol)


@pytest.fixture(scope="module")
def real(vol, e03):
    return run_e04.run(vol, build_vol_design(vol), *e03, **E04_FAST)


# ------------------------------------------------------------------ components

def test_event_inputs_flags_counts_and_shift():
    v = with_earnings(synth_vol(S=200))
    S, A = v.shape
    E1, E5 = event_inputs(v, 1), event_inputs(v, 5)
    flags = v.earnings_next.ravel()
    assert np.array_equal(E1[:, 0], flags)
    d, j = 50, 3
    window = v.earnings_next[d: d + 5, j].sum()  # flags at d..d+4 name sessions d+1..d+5
    assert E5[d * A + j, 0] == window
    Es = event_inputs(v, 1, earnings_shift=1)
    assert np.array_equal(Es.reshape(S, A, 4)[1:, :, 0], v.earnings_next[:-1])
    assert (Es.reshape(S, A, 4)[0, :, 0] == 0).all()
    Ee = event_inputs(v, 1, earnings_shift=-1)
    assert np.array_equal(Ee.reshape(S, A, 4)[:-1, :, 0], v.earnings_next[1:])
    assert (Ee.reshape(S, A, 4)[-1, :, 0] == 0).all()


def test_fit_harx_recovers_event_coefficient():
    rng = np.random.default_rng(1)
    N = 6000
    H3 = rng.normal(size=(N, 3))
    E = np.column_stack([(rng.random(N) < 0.05), (rng.random(N) < 0.1), np.zeros(N), np.zeros(N)]).astype(float)
    E[:, 2] = rng.random(N) < 0.05
    y = 0.2 + H3 @ [0.4, 0.3, 0.2] + E @ [1.0, 0.3, 0.2, 0.0] + rng.normal(0, 0.3, N)
    fit = np.arange(N) < 4000
    F, c = fit_harx(H3, E, y, fit, ~fit)
    assert c["earnings"] == pytest.approx(1.0, abs=0.05) and c["macro"] == pytest.approx(0.3, abs=0.05)
    assert np.isnan(F[fit]).all() and np.isfinite(F[~fit]).all()


def test_fit_harx_asset_shares_event_coefficient_across_assets():
    rng = np.random.default_rng(2)
    N, A = 6000, 3
    a = rng.integers(0, A, N)
    H3 = rng.normal(size=(N, 3))
    E = np.zeros((N, 4)); E[:, 0] = rng.random(N) < 0.05
    level = np.array([-1.0, 0.0, 1.0])[a]
    y = level + H3 @ [0.5, 0.2, 0.1] + 0.8 * E[:, 0] + rng.normal(0, 0.3, N)
    fit = np.arange(N) < 4000
    F, c = fit_harx_asset(H3, E, y, a, fit, ~fit, A)
    assert c["earnings"] == pytest.approx(0.8, abs=0.05)
    ref = np.exp(level + H3 @ [0.5, 0.2, 0.1] + 0.8 * E[:, 0]) * np.exp(0.3 ** 2 / 2)
    assert np.mean(np.abs(F[~fit] / ref[~fit] - 1)) < 0.03


# ------------------------------------------------------------------ runner end to end

def test_real_mode_synthetic_is_valid_and_harx_uses_the_event(real):
    out, F = real
    assert out["validity"]["run_valid"], out["validity"]
    assert out["n_rows"] == out["n_rows_e03"]  # same rows as E03's evaluation
    c1 = [c for c in out["coefficients"] if c["horizon"] == 1]
    assert all(abs(c["earnings"] - JUMP) < 0.4 for c in c1)
    assert out["verdict"] in ("ridge beats harx (material)", "ridge beats harx (detectable, not material)",
                              "harx beats ridge", "no significant difference")


def test_forecasts_only_on_test_sessions(real, vol):
    out, F = real
    D = build_vol_design(vol)
    for f in F.values():
        assert np.isnan(f[D.s < E04_FAST["initial"]]).all()


def test_smoke_mode_passes_applicable_controls(vol, e03):
    out, _ = run_e04.run(vol, build_vol_design(vol), *e03, smoke=True, seed=3, **E04_FAST)
    v = out["validity"]
    assert v["positive_harx_beats_har_on_earnings"] is None and v["shift_loses_half_the_gain"] is None
    assert v["shift_early_loses_half_the_gain"] is None
    assert v["reuse_integrity"] and v["run_valid"]


# ------------------------------------------------------------------ each control can fail

def test_positive_control_fails_when_event_dates_are_wrong():
    v = with_earnings(synth_vol(), decoy=True)
    e = e03_arrays(v)
    out, _ = run_e04.run(v, build_vol_design(v), *e, **E04_FAST)
    assert out["validity"]["positive_harx_beats_har_on_earnings"] is False


def test_shift_control_fails_without_a_shift(vol, e03):
    out, _ = run_e04.run(vol, build_vol_design(vol), *e03, earnings_shift=0, horizons=(1,), **E04_FAST)
    assert out["validity"]["shift_loses_half_the_gain"] is False


def test_early_shift_control_fails_without_a_shift(vol, e03):
    out, _ = run_e04.run(vol, build_vol_design(vol), *e03, earnings_shift_early=0, horizons=(1,), **E04_FAST)
    assert out["validity"]["shift_early_loses_half_the_gain"] is False and not out["validity"]["run_valid"]


def test_early_shift_control_passes_on_correct_data(real):
    out, _ = real
    c = out["controls"]
    assert out["validity"]["shift_early_loses_half_the_gain"]
    assert c["shift_early_earnings_rows"]["rel_improvement"] < 0.5 * c["positive_earnings_rows"]["rel_improvement"]


def test_reuse_integrity_fails_when_reused_forecasts_differ(vol, e03):
    arrays, ref = e03
    out, _ = run_e04.run(vol, build_vol_design(vol), arrays, ref + 0.01, horizons=(1,), **E04_FAST)
    assert out["validity"]["reuse_integrity"] is False and not out["validity"]["run_valid"]
