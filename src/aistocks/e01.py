"""E01: does a cross-sectional signal exist, at which horizon, and does it survive costs?

See docs/experiments/E01_preregistration.md for the frozen protocol. This module holds the models,
selection on validation folds only, out-of-sample scoring, and evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .accounting import simulate
from .stats import rank_ic, stationary_bootstrap_indices

RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4)
HGB_GRID = ({"max_leaf_nodes": 31, "min_samples_leaf": 500}, {"max_leaf_nodes": 31, "min_samples_leaf": 2000})
HGB_COMMON = {"learning_rate": 0.05, "l2_regularization": 1.0, "max_iter": 300, "early_stopping": False}
HGB_STAGES = (50, 100, 150, 200, 300)


# ----------------------------------------------------------------- cross-section helpers

def to_matrix(values: np.ndarray, t: np.ndarray, a: np.ndarray, n_assets: int):
    """Rows -> (T, A) matrix over the unique cross-section ids in t (sorted). Missing = NaN."""
    ut, inv = np.unique(t, return_inverse=True)
    m = np.full((len(ut), n_assets), np.nan)
    m[inv, a] = values
    return m, ut


def cs_demean(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    ut, inv = np.unique(t, return_inverse=True)
    ok = np.isfinite(y)
    sums = np.bincount(inv[ok], y[ok], minlength=len(ut))
    cnt = np.bincount(inv[ok], minlength=len(ut))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sums / cnt
    return y - mean[inv]


def mean_ic(score, y, t, a, n_assets) -> float:
    S, _ = to_matrix(score, t, a, n_assets)
    Y, _ = to_matrix(y, t, a, n_assets)
    ic = rank_ic(S, Y)
    return float(np.nanmean(ic)) if np.isfinite(ic).any() else float("nan")


def ic_by_session(score, y, t, a, s, n_assets) -> tuple[np.ndarray, np.ndarray]:
    """Per-session mean of per-cross-section rank IC. Returns (session ids, mean IC)."""
    S, ut = to_matrix(score, t, a, n_assets)
    Y, _ = to_matrix(y, t, a, n_assets)
    ic = rank_ic(S, Y)
    _, first_row = np.unique(t, return_index=True)
    sess_of_t = s[first_row]
    us, inv = np.unique(sess_of_t, return_inverse=True)
    ok = np.isfinite(ic)
    sums = np.bincount(inv[ok], ic[ok], minlength=len(us))
    cnt = np.bincount(inv[ok], minlength=len(us))
    with np.errstate(invalid="ignore", divide="ignore"):
        return us, np.where(cnt > 0, sums / cnt, np.nan)


def bootstrap_test(x: np.ndarray, mean_block: float = 10, n_boot: int = 2000, seed: int = 0):
    """Mean, 95% percentile CI and two-sided p-value (centred bootstrap) for a dependent series."""
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    m = x.mean()
    boots = np.array([x[stationary_bootstrap_indices(len(x), mean_block, rng)].mean() for _ in range(n_boot)])
    p = float(np.mean(np.abs(boots - m) >= abs(m)))
    return float(m), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)), max(p, 1.0 / n_boot)


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    n, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (n - i) * p))
        out[k] = running
    return out


# ----------------------------------------------------------------- models

class Standardizer:
    def fit(self, X):
        self.mu = np.nanmean(X, axis=0)
        self.sd = np.nanstd(X, axis=0)
        self.sd[~np.isfinite(self.sd) | (self.sd == 0)] = 1.0
        self.mu[~np.isfinite(self.mu)] = 0.0
        return self

    def transform(self, X):
        Z = (X - self.mu) / self.sd
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class Selection:
    params: dict
    val_ic: float
    tried: list = field(default_factory=list)


def fit_ridge(Xtr, ytr, Xva, yva, va_ctx, n_assets, alphas=RIDGE_ALPHAS):
    """Choose alpha by validation rank IC; refit on train+val. Default grid = E01's frozen grid."""
    sc = Standardizer().fit(Xtr)
    tried = []
    for alpha in alphas:
        m = Ridge(alpha=alpha).fit(sc.transform(Xtr), ytr)
        tried.append(({"alpha": alpha}, mean_ic(m.predict(sc.transform(Xva)), yva, *va_ctx, n_assets)))
    best = max(tried, key=lambda x: -np.inf if np.isnan(x[1]) else x[1])
    Xall, yall = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    sc2 = Standardizer().fit(Xall)
    model = Ridge(alpha=best[0]["alpha"]).fit(sc2.transform(Xall), yall)
    return (lambda X: model.predict(sc2.transform(X))), Selection(best[0], best[1], tried)


def fit_hgb(Xtr, ytr, Xva, yva_cont, va_ctx, n_assets, classifier: bool, yva_cls=None,
            grid=HGB_GRID, common=HGB_COMMON, stages_kept=HGB_STAGES):
    """Choose (config, n_iter) by validation rank IC of the score vs the continuous label; refit on train+val.
    Default grid = E01's frozen grid."""
    tried = []
    Est = HistGradientBoostingClassifier if classifier else HistGradientBoostingRegressor
    for cfg in grid:
        m = Est(**common, **cfg, random_state=0).fit(Xtr, ytr)
        stages = m.staged_predict_proba(Xva) if classifier else m.staged_predict(Xva)
        for i, pred in enumerate(stages, start=1):
            if i in stages_kept:
                score = _class_score(pred, m.classes_) if classifier else pred
                tried.append(({**cfg, "max_iter": i}, mean_ic(score, yva_cont, *va_ctx, n_assets)))
    best = max(tried, key=lambda x: -np.inf if np.isnan(x[1]) else x[1])
    params = {**common, **best[0]}
    yall = np.concatenate([ytr, yva_cls if classifier else yva_cont])
    model = Est(**params, random_state=0).fit(np.vstack([Xtr, Xva]), yall)
    if classifier:
        return (lambda X: _class_score(model.predict_proba(X), model.classes_)), Selection(best[0], best[1], tried)
    return model.predict, Selection(best[0], best[1], tried)


def _class_score(proba, classes) -> np.ndarray:
    c = list(classes)
    up = proba[:, c.index(1.0)] if 1.0 in c else 0.0
    dn = proba[:, c.index(-1.0)] if -1.0 in c else 0.0
    return up - dn


# ----------------------------------------------------------------- economics

def tercile_weights(score_row: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Dollar-neutral: long the top third, short the bottom third (equal weight), gross exposure 1."""
    w = np.zeros_like(score_row)
    idx = np.flatnonzero(ok)
    n = len(idx) // 3
    if n == 0:
        return w
    order = idx[np.argsort(score_row[idx], kind="stable")]
    w[order[-n:]] = 0.5 / n
    w[order[:n]] = -0.5 / n
    return w


def strategy_daily_returns(score, y_raw, s, k, a, n_assets, horizon, cost_rates=(0.0, 1e-4, 2.5e-4)):
    """Non-overlapping trades: decisions every `horizon` minutes starting at slot 14 (09:45), or a single
    decision at slot 29 (10:00) for horizon 'close'. Flatten at each session's end (charged).
    Returns {cost_rate: (session ids, daily net returns)}, break-even one-way cost, mean turnover per day."""
    keep = (k == 29) if horizon == "close" else (((k - 14) % horizon) == 0)
    s, k, a, score, y_raw = s[keep], k[keep], a[keep], score[keep], y_raw[keep]
    key = s.astype(np.int64) * 1000 + k  # one decision per (session, slot)
    SC, ukey = to_matrix(score, key, a, n_assets)
    YR, _ = to_matrix(y_raw, key, a, n_assets)
    dec_sess = ukey // 1000
    ok = np.isfinite(SC) & np.isfinite(YR)
    Wd = np.array([tercile_weights(np.nan_to_num(SC[i]), ok[i]) for i in range(len(ukey))])
    Rd = np.where(ok, np.expm1(np.nan_to_num(YR)), 0.0)
    # insert a flatten period after the last decision of each session
    sess = np.unique(dec_sess)
    last_of_sess = np.r_[dec_sess[1:] != dec_sess[:-1], True]
    n_rows = len(ukey) + len(sess)
    W = np.zeros((n_rows, n_assets)); R = np.zeros((n_rows, n_assets)); ps = np.empty(n_rows, dtype=np.int64)
    pos = np.arange(len(ukey)) + np.r_[0, np.cumsum(last_of_sess)[:-1]]
    W[pos], R[pos], ps[pos] = Wd, Rd, dec_sess
    flat_pos = pos[last_of_sess] + 1
    ps[flat_pos] = dec_sess[last_of_sess]
    _, sinv = np.unique(ps, return_inverse=True)
    out = {}
    for c in cost_rates:
        res = simulate(W, R, c)
        log_daily = np.bincount(sinv, np.log1p(res.net_returns), minlength=len(sess))
        out[c] = (sess, np.expm1(log_daily))
    res0 = simulate(W, R, 0.0)
    be = res0.gross_returns.sum() / res0.turnover.sum() if res0.turnover.sum() > 0 else np.nan
    return out, float(be), float(res0.turnover.sum() / len(sess))
