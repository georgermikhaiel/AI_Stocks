"""E03: volatility forecasting, learned models vs per-asset HAR. See docs/experiments/E03_preregistration*.md.

Rows are (decision session d, asset). Every input uses sessions <= d (plus the published calendar for session d+1:
events, early close, weekday). Targets: y_H(d) = log mean RV² over d+1 .. d+H (volatility.target_variance).
Log-scale models are converted to a variance forecast with Duan's smearing factor, the mean of exp(residual) over the
model's own fitting rows. Losses are computed against the realised target variance tv = exp(y).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from . import config
from .daily import DailyBars, daily_features, daily_returns, open_to_open_simple
from .e01 import Standardizer
from .e02 import event_flags_next
from .panel import Panel
from .stats import stationary_bootstrap_indices
from .volatility import har_terms, realised_variance

ETFS = config.SYMBOLS[:15]
HORIZONS = (1, 5)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4)
HGB_COMMON = {"learning_rate": 0.05, "l2_regularization": 1.0, "max_leaf_nodes": 15, "early_stopping": False}
HGB_GRID = ({"min_samples_leaf": 100}, {"min_samples_leaf": 400})
HGB_STAGES = (50, 100, 200, 400)
EWMA_LAMBDA = 0.94
ABS_EPS = 1e-4
HAR_NAMES = ("har_1", "har_5", "har_22")
MIN_ROWS_PER_ASSET = 50  # per-asset HAR needs at least this many fitting rows, else no forecast for that asset
Z50, Z90 = 0.6744897501960817, 1.6448536269514722


@dataclass
class VolData:
    dates: list
    symbols: list
    rv2: np.ndarray  # (S, A) regular-session 5-minute subsampled RV²
    overnight: np.ndarray  # (S, A) log(open_d + div) / close_{d-1}
    intraday: np.ndarray  # (S, A) log close_d / open_d
    ret_1d: np.ndarray  # (S, A)
    relvol: np.ndarray  # (S, A)
    oo_ret: np.ndarray  # (S, A) simple return open_{d+1} -> open_{d+2} (period of decision d)
    early_close: np.ndarray  # (S,) bool
    macro_next: np.ndarray  # (S,) CPI/NFP on session d+1
    fomc_next: np.ndarray  # (S,)
    earnings_next: np.ndarray | None = None  # (S, A) own earnings on session d+1

    @property
    def shape(self):
        return self.rv2.shape


def load_earnings() -> pl.DataFrame | None:
    """data/events/earnings.csv (prerequisite 2): columns symbol, session (the first regular session whose trading
    reflects the announcement). Absent until the SEC fetch is done."""
    path = config.ROOT / "data/events/earnings.csv"
    if not path.exists():
        return None
    return pl.read_csv(path).with_columns(pl.col("session").str.to_date())


def earnings_flags_next(dates, symbols, earnings: pl.DataFrame | None) -> np.ndarray | None:
    if earnings is None:
        return None
    out = np.zeros((len(dates), len(symbols)), np.float32)
    di, si = {d: i for i, d in enumerate(dates)}, {s: j for j, s in enumerate(symbols)}
    for row in earnings.iter_rows(named=True):
        i, j = di.get(row["session"]), si.get(row["symbol"])
        if i is not None and j is not None and i > 0:
            out[i - 1, j] = 1.0
    return out


def vol_data(p: Panel, b: DailyBars, events=None, earnings=None) -> VolData:
    if list(p.dates) != list(b.dates) or list(p.symbols) != list(b.symbols):
        raise ValueError("panel and daily bars must cover the same sessions and symbols")
    r = daily_returns(b)
    ev = event_flags_next(b.dates, events)
    return VolData(list(b.dates), list(b.symbols), realised_variance(p), r["overnight"], r["intraday"], r["ret_1d"],
                   daily_features(b)["relvol"], open_to_open_simple(b), p.n_bars < config.FULL_SESSION_BARS,
                   ev["macro_next"], ev["fomc_next"], earnings_flags_next(b.dates, b.symbols, earnings))


# ----------------------------------------------------------------- design

@dataclass
class VolDesign:
    X: np.ndarray  # (N, F); the first three columns are the HAR terms
    names: list
    s: np.ndarray
    a: np.ndarray
    S: int
    A: int

    @property
    def har(self):
        return self.X[:, :3]

    def col(self, name):
        return self.X[:, self.names.index(name)]


def _next(x: np.ndarray, fill=0.0) -> np.ndarray:
    out = np.full_like(x, fill, dtype=float)
    out[:-1] = x[1:]
    return out


def har_cube(rv2: np.ndarray) -> np.ndarray:
    h = har_terms(rv2)
    return np.stack([h[k] for k in HAR_NAMES], axis=-1)  # (S, A, 3)


def build_vol_design(v: VolData, market: str = "SPY") -> VolDesign:
    S, A = v.shape
    H3 = har_cube(v.rv2)
    cols, names = [H3[..., k] for k in range(3)], list(HAR_NAMES)

    def add(x, name):
        cols.append(np.broadcast_to(x, (S, A)) if np.ndim(x) == 2 else np.repeat(np.asarray(x, float)[:, None], A, 1))
        names.append(name)

    with np.errstate(invalid="ignore", divide="ignore"):
        add(np.log(np.abs(v.overnight) + ABS_EPS), "log_abs_overnight")
        add(np.minimum(v.ret_1d, 0.0), "neg_ret_1d")
        add(np.log(np.abs(v.intraday) + ABS_EPS), "log_abs_intraday")
    mi = v.symbols.index(market)
    for k, n in enumerate(HAR_NAMES):
        add(H3[:, mi, k], f"mkt_{n}")
    for k, n in enumerate(HAR_NAMES):
        x = H3[..., k]
        cnt = np.isfinite(x).sum(axis=1)
        add(np.where(cnt > 0, np.nansum(np.where(np.isfinite(x), x, 0.0), axis=1) / np.maximum(cnt, 1), np.nan), f"cs_{n}")
    add(v.relvol, "relvol")
    add(v.macro_next, "macro_next")
    add(v.fomc_next, "fomc_next")
    if v.earnings_next is not None:
        add(v.earnings_next, "earnings_next")
    add(_next(v.early_close.astype(float)), "early_close_next")
    wd = np.array([d.weekday() for d in v.dates])
    wd_next = np.full(S, -1)
    wd_next[:-1] = wd[1:]
    for k, day in enumerate(("mon", "tue", "wed", "thu")):
        add((wd_next == k).astype(float), f"next_{day}")
    X = np.stack(cols, axis=-1).reshape(S * A, -1).astype(float)
    s_idx, a_idx = np.meshgrid(np.arange(S), np.arange(A), indexing="ij")
    return VolDesign(X, names, s_idx.ravel(), a_idx.ravel(), S, A)


# ----------------------------------------------------------------- loss and baselines

def qlike(tv: np.ndarray, F: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        r = tv / F
        return r - np.log(r) - 1.0


def sq_err(tv, F):
    return (tv - F) ** 2


def ewma(rv2: np.ndarray, lam: float = EWMA_LAMBDA) -> np.ndarray:
    """(S, A) EWMA of RV² through session d. Starts at the first finite value; a missing session carries the
    previous value forward."""
    S, A = rv2.shape
    out = np.full((S, A), np.nan)
    cur = np.full(A, np.nan)
    for d in range(S):
        x = rv2[d]
        upd = np.isfinite(x)
        cur = np.where(upd & np.isnan(cur), x, cur)
        cur = np.where(upd, lam * cur + (1 - lam) * x, cur) if d else cur
        out[d] = cur
    return out


def baseline_forecasts(v: VolData, H: int) -> dict[str, np.ndarray]:
    """Long (N,) variance forecasts of the two unfitted baselines."""
    rw = v.rv2 if H == 1 else np.exp(har_terms(v.rv2)["har_5"])
    return {"rw": rw.ravel(), "ewma": ewma(v.rv2).ravel()}


# ----------------------------------------------------------------- fitted models (log scale + smearing)

def smear(resid: np.ndarray) -> float:
    return float(np.mean(np.exp(resid)))


def session_means(x: np.ndarray, s: np.ndarray, rows: np.ndarray, S: int) -> np.ndarray:
    """(S,) mean of x over `rows` within each session; NaN where a session has none."""
    sums = np.bincount(s[rows], weights=x[rows], minlength=S)
    cnt = np.bincount(s[rows], minlength=S)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, sums / cnt, np.nan)


def _ols(X, y):
    A1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A1, y, rcond=None)
    return beta, smear(y - A1 @ beta)


def _ols_pred(beta, X):
    return beta[0] + X @ beta[1:]


def fit_har(H3, y, a, fit, test, per_asset=True, n_assets=None, min_rows=MIN_ROWS_PER_ASSET):
    """HAR on the log scale by OLS; returns (N,) variance forecasts on `test` rows with finite inputs (NaN elsewhere)."""
    ok = np.isfinite(H3).all(axis=1)
    fit, test = fit & ok & np.isfinite(y), test & ok
    F = np.full(len(y), np.nan)
    groups = range(int(n_assets if n_assets is not None else a.max() + 1)) if per_asset else [None]
    for g in groups:
        f_rows, t_rows = (fit, test) if g is None else (fit & (a == g), test & (a == g))
        if f_rows.sum() < min_rows or not t_rows.any():
            continue
        beta, sm = _ols(H3[f_rows], y[f_rows])
        F[t_rows] = np.exp(_ols_pred(beta, H3[t_rows])) * sm
    return F


def _val_loss(y_va, F_va, s_va, S):
    return float(np.nanmean(session_means(qlike(np.exp(y_va), F_va), s_va, np.ones(len(s_va), bool), S)))


def fit_ridge_q(X, y, s, tr, va, te, S, alphas=RIDGE_ALPHAS):
    """Ridge on log target; alpha by mean validation QLIKE; refit on train + validation. Missing inputs -> 0 after
    standardisation."""
    tr, va = tr & np.isfinite(y), va & np.isfinite(y)
    sc = Standardizer().fit(X[tr])
    Ztr, Zva = sc.transform(X[tr]), sc.transform(X[va])
    tried = []
    for alpha in alphas:
        m = Ridge(alpha=alpha).fit(Ztr, y[tr])
        sm = smear(y[tr] - m.predict(Ztr))
        tried.append((alpha, _val_loss(y[va], np.exp(m.predict(Zva)) * sm, s[va], S)))
    alpha = min(tried, key=lambda t: np.inf if np.isnan(t[1]) else t[1])[0]
    fit = tr | va
    sc2 = Standardizer().fit(X[fit])
    Zf = sc2.transform(X[fit])
    m = Ridge(alpha=alpha).fit(Zf, y[fit])
    sm = smear(y[fit] - m.predict(Zf))
    F = np.full(len(y), np.nan)
    F[te] = np.exp(m.predict(sc2.transform(X[te]))) * sm
    return F, {"alpha": alpha, "val_qlike": dict((str(a_), l_) for a_, l_ in tried)}


def fit_hgb_q(X, y, s, tr, va, te, S, grid=HGB_GRID, common=HGB_COMMON, stages=HGB_STAGES):
    """Gradient-boosted trees on log target; (min_samples_leaf, iterations) by mean validation QLIKE; refit on
    train + validation. Missing inputs are left missing."""
    tr, va = tr & np.isfinite(y), va & np.isfinite(y)
    tried = []
    for cfg in grid:
        m = HistGradientBoostingRegressor(**common, **cfg, max_iter=max(stages), random_state=0).fit(X[tr], y[tr])
        for i, (ptr, pva) in enumerate(zip(m.staged_predict(X[tr]), m.staged_predict(X[va])), start=1):
            if i in stages:
                tried.append(({**cfg, "max_iter": i}, _val_loss(y[va], np.exp(pva) * smear(y[tr] - ptr), s[va], S)))
    best = min(tried, key=lambda t: np.inf if np.isnan(t[1]) else t[1])[0]
    fit = tr | va
    m = HistGradientBoostingRegressor(**common, **best, random_state=0).fit(X[fit], y[fit])
    sm = smear(y[fit] - m.predict(X[fit]))
    F = np.full(len(y), np.nan)
    F[te] = np.exp(m.predict(X[te])) * sm
    return F, {"params": best, "val_qlike": [[str(c), l_] for c, l_ in tried]}


# ----------------------------------------------------------------- evaluation helpers

def paired_bootstrap(x: np.ndarray, z: np.ndarray, mean_block=10, n_boot=2000, seed=0):
    """Per-session loss series of a model (x) and a reference (z), aligned. Returns the mean difference x - z with a
    95% CI and centred two-sided p-value, and the relative improvement 1 - mean(x)/mean(z) with a 95% CI. The same
    resampled sessions are used for both."""
    ok = np.isfinite(x) & np.isfinite(z)
    x, z = x[ok], z[ok]
    d = x - z
    rng = np.random.default_rng(seed)
    bd, br = np.empty(n_boot), np.empty(n_boot)
    with np.errstate(invalid="ignore", divide="ignore"):  # a zero reference loss only arises in planted-failure tests
        for i in range(n_boot):
            idx = stationary_bootstrap_indices(len(d), mean_block, rng)
            bd[i] = d[idx].mean()
            br[i] = 1 - x[idx].mean() / z[idx].mean()
        rel = float(1 - x.mean() / z.mean())
    m = d.mean()
    p = max(float(np.mean(np.abs(bd - m) >= abs(m))), 1.0 / n_boot)
    return {"mean_diff": float(m), "diff_lo": float(np.quantile(bd, 0.025)), "diff_hi": float(np.quantile(bd, 0.975)),
            "p": p, "rel_improvement": rel, "rel_lo": float(np.quantile(br, 0.025)),
            "rel_hi": float(np.quantile(br, 0.975)), "n_sessions": int(ok.sum())}


def session_rel_improvement(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per-session relative improvement 1 - L_model / L_ref of aligned per-session losses (NaN where undefined)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = 1 - x / z
    return np.where(np.isfinite(r), r, np.nan)


def paired_median(x: np.ndarray, z: np.ndarray, mean_block=10, n_boot=2000, seed=0):
    """Primary E03 statistic: the median over sessions of the per-session relative improvement 1 - L_model / L_ref,
    with a stationary-block-bootstrap 95% CI and a two-sided centred p-value. Positive = the model has lower loss on
    the typical session. A few shock sessions cannot dominate it, unlike the mean QLIKE difference."""
    r = session_rel_improvement(x, z)
    r = r[np.isfinite(r)]
    if not len(r):  # reference loss zero on every session (only in planted-failure tests)
        return {"median_rel": float("nan"), "median_lo": float("nan"), "median_hi": float("nan"), "p": 1.0,
                "win_rate": float("nan"), "n_sessions": 0}
    rng = np.random.default_rng(seed)
    boots = np.array([np.median(r[stationary_bootstrap_indices(len(r), mean_block, rng)]) for _ in range(n_boot)])
    m = float(np.median(r))
    p = max(float(np.mean(np.abs(boots - m) >= abs(m))), 1.0 / n_boot)
    return {"median_rel": m, "median_lo": float(np.quantile(boots, 0.025)), "median_hi": float(np.quantile(boots, 0.975)),
            "p": p, "win_rate": float(np.mean(r > 0)), "n_sessions": int(len(r))}


def scaling_factor(num_sq: np.ndarray, tv: np.ndarray, a: np.ndarray, rows: np.ndarray, A: int) -> np.ndarray:
    """(A,) per-asset ratio sum(num²) / sum(tv) over `rows` with both finite (fitting data only). NaN if none."""
    ok = rows & np.isfinite(num_sq) & np.isfinite(tv)
    num = np.bincount(a[ok], weights=num_sq[ok], minlength=A)
    den = np.bincount(a[ok], weights=tv[ok], minlength=A)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def coverage(z: np.ndarray) -> dict:
    z = z[np.isfinite(z)]
    if not len(z):
        return {"n": 0, "cov50": None, "cov90": None}
    return {"n": int(len(z)), "cov50": float(np.mean(np.abs(z) < Z50)), "cov90": float(np.mean(np.abs(z) < Z90))}


def risk_targeting_rmse(w_ret: np.ndarray, month: np.ndarray, target_ann: float = 0.10, min_days: int = 10):
    """RMSE over calendar months of log(realised / target) annualised volatility of a position's daily returns
    (realised volatility about zero). NaN if no month has `min_days` observations."""
    ok = np.isfinite(w_ret)
    errs = []
    for mth in np.unique(month[ok]):
        r = w_ret[ok & (month == mth)]
        if len(r) >= min_days:
            vol = np.sqrt(252 * np.mean(r ** 2))
            if vol > 0:
                errs.append(np.log(vol / target_ann))
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan")


def permute_finite(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Values shuffled across all finite positions (smoke mode and canaries)."""
    out = np.full_like(x, np.nan, dtype=float)
    ok = np.isfinite(x)
    out[ok] = rng.permutation(x[ok])
    return out


def month_index(dates) -> np.ndarray:
    return np.array([d.year * 12 + d.month for d in dates])


def shifted_har(H3_cube: np.ndarray, k: int = 1) -> np.ndarray:
    """Shift control: HAR inputs from session d+k used at decision d (look-ahead). k = 0 returns the real inputs."""
    if k == 0:
        return H3_cube.reshape(-1, 3)
    out = np.full_like(H3_cube, np.nan)
    out[:-k] = H3_cube[k:]
    return out.reshape(-1, 3)


def dev_session_range():
    return dt.date(2023, 4, 3), config.HOLDOUT_FIRST_SESSION - dt.timedelta(days=1)
