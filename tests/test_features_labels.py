import copy

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from aistocks.features import compute_features
from aistocks.labels import forward_log_return
from aistocks.panel import Panel, ffill_close


def clone(p: Panel) -> Panel:
    return copy.deepcopy(p)


def perturb_future(p: Panel, s: int, k: int, rng) -> Panel:
    """Randomly change everything strictly after slot k of session s and in all later sessions:
    prices, volumes, and which bars exist (fault injection)."""
    q = clone(p)
    S, M, A = q.shape
    mask = np.zeros((S, M, A), bool)
    mask[s, k + 1 :] = True
    mask[s + 1 :] = True
    f = np.exp(rng.normal(0, 0.05, size=(S, M, A)))
    for name in ("open", "high", "low", "close"):
        arr = getattr(q, name)
        arr[mask] = (np.nan_to_num(arr, nan=100.0) * f)[mask]
    q.volume[mask] = rng.integers(0, 10_000, size=mask.sum())
    flip = mask & (rng.random((S, M, A)) < 0.3)
    q.observed[flip] = ~q.observed[flip]
    for name in ("open", "high", "low", "close"):
        getattr(q, name)[mask & ~q.observed] = np.nan
    q.volume[mask & ~q.observed] = 0
    return q


@settings(max_examples=25, deadline=None)
@given(data=st.data())
def test_features_are_causal(panel_gappy, data):
    p = panel_gappy
    S, M, A = p.shape
    s = data.draw(st.integers(0, S - 1))
    k = data.draw(st.integers(0, int(p.n_bars[s]) - 1))
    rng = np.random.default_rng(data.draw(st.integers(0, 10_000)))
    f0 = compute_features(p)
    f1 = compute_features(perturb_future(p, s, k, rng))
    for name in f0:
        np.testing.assert_array_equal(f0[name][s, : k + 1], f1[name][s, : k + 1], err_msg=name)
        np.testing.assert_array_equal(f0[name][:s], f1[name][:s], err_msg=name)


def test_feature_oracles(panel_full):
    p = panel_full
    f = compute_features(p)
    c = p.close
    s, k, a = 6, 100, 2
    assert f["ret_5m"][s, k, a] == pytest.approx(np.log(c[s, k, a] / c[s, k - 5, a]), rel=1e-5)
    assert f["ret_since_open"][s, k, a] == pytest.approx(np.log(c[s, k, a] / p.open[s, 0, a]), rel=1e-5)
    prev_last = c[s - 1, p.n_bars[s - 1] - 1, a]
    assert f["gap"][s, k, a] == pytest.approx(np.log(p.open[s, 0, a] / prev_last), rel=1e-5)
    r1 = np.diff(np.log(c[s, k - 15 : k + 1, a]))
    assert f["rv_15m"][s, k, a] == pytest.approx(np.sqrt((r1**2).sum()), rel=1e-4)
    vs = p.volume[s, k - 14 : k + 1, a].sum()
    base = np.mean([p.volume[j, :, a].sum() / p.n_bars[j] for j in range(s - 5, s)])
    assert f["relvol_15m"][s, k, a] == pytest.approx(np.log((vs + 1) / (15 * base + 1)), rel=1e-4)
    assert np.isnan(f["relvol_15m"][:5]).all()  # no 5-session baseline yet
    assert np.isnan(f["ret_5m"][s, :5]).all() and np.isnan(f["gap"][0]).all()
    assert f["minutes_since_open"][s, k, a] == k + 1


def test_features_nan_outside_early_close(panel_full):
    p = panel_full
    f = compute_features(p)
    i = int(np.argmin(p.n_bars))
    assert p.n_bars[i] == 210
    for v in f.values():
        assert np.isnan(v[i, 210:]).all()
    assert f["minutes_to_close"][i, 209, 0] == 0


def test_features_metamorphic_price_scale_and_permutation(panel_full):
    p = panel_full
    f0 = compute_features(p)
    q = clone(p)
    scale = np.array([0.1, 2.0, 7.0, 1.0, 3.3, 50.0])
    for name in ("open", "high", "low", "close"):
        setattr(q, name, getattr(q, name) * scale)
    f1 = compute_features(q)
    for name in ("ret_1m", "ret_60m", "ret_since_open", "gap", "prev_session_ret", "rv_60m", "relvol_15m"):
        np.testing.assert_allclose(f0[name], f1[name], rtol=1e-4, atol=1e-6, equal_nan=True, err_msg=name)
    perm = np.array([3, 0, 5, 1, 4, 2])
    q = clone(p)
    for name in ("open", "high", "low", "close", "volume", "observed"):
        setattr(q, name, getattr(q, name)[:, :, perm])
    f2 = compute_features(q)
    for name in f0:
        np.testing.assert_array_equal(f0[name][:, :, perm], f2[name], err_msg=name)


# ---------------- labels ----------------

def test_label_oracle_next_open_entry(panel_full):
    p = panel_full
    lab, es, xs = forward_log_return(p, 5)
    s, k, a = 3, 50, 1
    assert es[s, k, a] == k + 1 and xs[s, k, a] == k + 6
    assert lab[s, k, a] == pytest.approx(np.log(p.open[s, k + 6, a] / p.open[s, k + 1, a]))


def test_label_never_crosses_session_and_close_label(panel_full):
    p = panel_full
    lab, _, _ = forward_log_return(p, 30)
    for s in range(p.shape[0]):
        n = p.n_bars[s]
        assert np.isnan(lab[s, n - 31 :]).all()  # k+1+30 >= n
        assert np.isfinite(lab[s, : n - 31]).all()
    lc, es, xs = forward_log_return(p, "close")
    s, k, a = 2, 300, 4
    n = p.n_bars[s]
    assert xs[s, k, a] == n - 1
    assert lc[s, k, a] == pytest.approx(np.log(p.close[s, n - 1, a] / p.open[s, k + 1, a]))
    assert np.isnan(lc[s, n - 1]).all()  # no bar left to enter


def test_label_missing_bar_tolerance():
    from conftest import et_to_utc, synth_long
    from aistocks import calendar
    from aistocks.panel import build_panel
    import datetime as dt
    sess = calendar.sessions(dt.date(2024, 5, 6), dt.date(2024, 5, 6))
    p = build_panel(synth_long(sess, ["A"], seed=5, extended_hours=False), sess, ["A"])
    for j in (11, 12):  # remove slots 11-12: entry for k=10 slides to 13
        p.observed[0, j, 0] = False
        p.open[0, j, 0] = p.close[0, j, 0] = np.nan
    lab, es, xs = forward_log_return(p, 5, tol=5)
    assert es[0, 10, 0] == 13 and xs[0, 10, 0] == 18  # horizon measured from the actual entry
    assert lab[0, 10, 0] == pytest.approx(np.log(p.open[0, 18, 0] / p.open[0, 13, 0]))
    # exit bar missing -> last trade before the exit time (close of slot 17)
    p.observed[0, 18, 0] = False; p.open[0, 18, 0] = p.close[0, 18, 0] = np.nan
    lab, es, xs = forward_log_return(p, 5, tol=5)
    assert lab[0, 10, 0] == pytest.approx(np.log(p.close[0, 17, 0] / p.open[0, 13, 0]))
    # h smaller than the entry slide must not collapse to a zero-length label (review finding)
    lab1, es1, xs1 = forward_log_return(p, 1, tol=5)
    assert xs1[0, 10, 0] == es1[0, 10, 0] + 1 and lab1[0, 10, 0] != 0.0
    lab2, es2, _ = forward_log_return(p, 5, tol=1)
    assert es2[0, 10, 0] == -1 and np.isnan(lab2[0, 10, 0])


@settings(max_examples=20, deadline=None)
@given(data=st.data())
def test_labels_use_only_strict_future(panel_gappy, data):
    """Entry is always after the decision slot, and perturbing the past/present does not change labels."""
    p = panel_gappy
    for h in (1, 5, 30, "close"):
        lab, es, xs = forward_log_return(p, h)
        valid = np.isfinite(lab)
        k = np.broadcast_to(np.arange(p.shape[1])[None, :, None], lab.shape)
        assert (es[valid] > k[valid]).all() and (xs[valid] >= es[valid]).all()
        assert (es[valid] - (k[valid] + 1) <= 5).all()  # entry slide within tol
        if h != "close":
            assert (xs[valid] - es[valid] == h).all()  # exact clock-time horizon
    # perturbing everything up to and including slot k (prices AND bar existence) leaves labels at k unchanged
    s_ = data.draw(st.integers(0, p.shape[0] - 1))
    k_ = data.draw(st.integers(0, int(p.n_bars[s_]) - 2))
    q = clone(p)
    rng = np.random.default_rng(k_ + 1)
    past = np.zeros(p.shape, bool); past[s_, : k_ + 1] = True; past[:s_] = True
    flip = past & (rng.random(p.shape) < 0.3)
    q.observed[flip] = ~q.observed[flip]
    fac = np.exp(rng.normal(0, 0.05, p.shape))
    for name in ("open", "high", "low", "close"):
        arr = getattr(q, name)
        arr[past] = (np.nan_to_num(arr, nan=100.0) * fac)[past]
        arr[past & ~q.observed] = np.nan
    for h in (1, 15, 60, "close"):
        a0, _, _ = forward_log_return(p, h)
        a1, _, _ = forward_log_return(q, h)
        np.testing.assert_array_equal(a0[s_, k_], a1[s_, k_])
    s = data.draw(st.integers(0, p.shape[0] - 1))
    k = data.draw(st.integers(0, int(p.n_bars[s]) - 2))
    q = clone(p)
    f = np.exp(np.random.default_rng(k).normal(0, 0.05, size=(k + 1, p.shape[2])))
    for name in ("open", "high", "low", "close"):
        getattr(q, name)[s, : k + 1] *= f
    a0, _, _ = forward_log_return(p, 15)
    a1, _, _ = forward_log_return(q, 15)
    np.testing.assert_array_equal(a0[s, k], a1[s, k])


def test_label_scale_invariance(panel_gappy):
    q = clone(panel_gappy)
    for name in ("open", "high", "low", "close"):
        setattr(q, name, getattr(q, name) * 3.7)
    a, _, _ = forward_log_return(panel_gappy, 15)
    b, _, _ = forward_log_return(q, 15)
    np.testing.assert_allclose(a, b, atol=1e-12, equal_nan=True)


def test_feature_label_disjoint_information(panel_full):
    """Leakage canary: shuffling the future (labels' inputs) must not change any feature at k,
    while it does change the labels. Confirms the two sides read disjoint slots."""
    p = panel_full
    s, k = 4, 120
    q = perturb_future(p, s, k, np.random.default_rng(0))
    l0, _, _ = forward_log_return(p, 15)
    l1, _, _ = forward_log_return(q, 15)
    assert not np.allclose(l0[s, k], l1[s, k], equal_nan=True)
    f0, f1 = compute_features(p), compute_features(q)
    for name in f0:
        np.testing.assert_array_equal(f0[name][s, k], f1[name][s, k])
