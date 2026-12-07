"""E02: daily cross-sectional signal net of costs. See docs/experiments/E02_preregistration*.md.

Reuses E01's model fitting, IC and bootstrap code. Adds the daily design, staggered-tranche economics and the
leakage controls required by the E01 close-out review (positive control, shift control).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .accounting import simulate
from .daily import DailyBars, daily_features, forward_label, open_to_open_simple
from .e01 import tercile_weights

RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
HGB_GRID = ({"max_leaf_nodes": 15, "min_samples_leaf": 100}, {"max_leaf_nodes": 15, "min_samples_leaf": 400})
HGB_COMMON = {"learning_rate": 0.05, "l2_regularization": 1.0, "max_iter": 200, "early_stopping": False}
HGB_STAGES = (25, 50, 100, 200)
HORIZONS = (1, 5)
OWN = ("ret_1d", "ret_5d", "ret_20d", "overnight", "intraday", "rv_5d", "rv_20d", "relvol")
DEMEANED = ("ret_1d", "ret_5d", "ret_20d", "overnight", "intraday", "rv_20d", "relvol")
MARKET = ("ret_1d", "ret_5d", "rv_20d")


@dataclass
class DailyDesign:
    X: np.ndarray  # (N, F)
    names: list
    s: np.ndarray  # decision session index
    a: np.ndarray  # asset index
    labels: dict  # H -> (N,)
    dates: list
    symbols: list

    @property
    def t(self):  # one cross-section per decision session
        return self.s


def event_flags_next(dates, events) -> dict[str, np.ndarray]:
    """Flags for session d+1, known at decision d from the published calendar."""
    S = len(dates)
    out = {"macro_next": np.zeros(S, np.float32), "fomc_next": np.zeros(S, np.float32)}
    if events is None:
        return out
    di = {d: i for i, d in enumerate(dates)}
    for row in events.iter_rows(named=True):
        i = di.get(row["date"])
        if i is None or i == 0:
            continue
        key = "macro_next" if row["event"] in ("CPI", "NFP") else "fomc_next" if row["event"] == "FOMC" else None
        if key:
            out[key][i - 1] = 1.0
    return out


def build_daily_design(b: DailyBars, events=None, market: str = "SPY", horizons=HORIZONS, feats=None) -> DailyDesign:
    S, A = b.shape
    f = daily_features(b) if feats is None else feats
    cols, names = [], []
    for k in OWN:
        cols.append(f[k]); names.append(k)
    for k in DEMEANED:
        with warnings.catch_warnings():  # sessions where no asset has a value (start of sample) give NaN, as intended
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(f[k], axis=1, keepdims=True)
        cols.append(f[k] - m); names.append(f"cs_{k}")
    mi = b.symbols.index(market)
    for k in MARKET:
        cols.append(np.repeat(f[k][:, mi:mi + 1], A, axis=1)); names.append(f"mkt_{k}")
    ev = event_flags_next(b.dates, events)
    for k, v in ev.items():
        cols.append(np.repeat(v[:, None], A, axis=1)); names.append(k)
    X = np.stack(cols, axis=-1)  # (S, A, F)
    labels = {H: forward_label(b, H) for H in horizons}
    s_idx, a_idx = np.meshgrid(np.arange(S), np.arange(A), indexing="ij")
    keep = np.isfinite(b.close).ravel()  # asset traded on the decision session
    return DailyDesign(X.reshape(S * A, -1)[keep], names, s_idx.ravel()[keep], a_idx.ravel()[keep],
                       {H: v.ravel()[keep] for H, v in labels.items()}, list(b.dates), list(b.symbols))


def rule_scores(D: DailyDesign) -> dict[str, np.ndarray]:
    return {"reversal_1d": -D.X[:, D.names.index("ret_1d")], "reversal_5d": -D.X[:, D.names.index("ret_5d")]}


# ----------------------------------------------------------------- economics

def tranche_weights(score: np.ndarray, s: np.ndarray, a: np.ndarray, entry_ok: np.ndarray, S: int, A: int, H: int) -> np.ndarray:
    """(S, A) portfolio weights held from open_{d+1} to open_{d+2} (period indexed by decision d).

    H staggered tranches, each 1/H of gross: the tranche formed at decision d holds tercile weights (gross 1/H)
    over periods d..d+H-1. Weights use only the score and whether the asset can be entered at open_{d+1}.
    Weights are held constant within a tranche (daily rebalanced to target), which slightly overstates turnover.
    """
    Wd = np.zeros((S, A))
    sc = np.full((S, A), np.nan); ok = np.zeros((S, A), bool)
    sc[s, a] = score; ok[s, a] = entry_ok
    for d in range(S):
        m = ok[d] & np.isfinite(sc[d])
        Wd[d] = tercile_weights(np.nan_to_num(sc[d]), m)
    W = np.zeros((S, A))
    for k in range(H):
        W[k:] += Wd[: S - k] / H
    return W


def strategy_daily(score, D: DailyDesign, b: DailyBars, H: int, sessions: np.ndarray, cost_rates=(1e-4, 2.5e-4, 5e-4),
                   returns=None):
    """Net daily returns over `sessions` (decision indices, contiguous blocks allowed), break-even one-way cost,
    turnover per day and the count of held positions whose period return was unavailable (set to 0).

    `returns` overrides the (S, A) open-to-open period returns (smoke mode passes permuted returns).
    Sessions whose period cannot close inside the sample (d > S - 3) must be excluded by the caller
    (see `closable_sessions`)."""
    S, A = b.shape
    entry_ok = np.isfinite(_next_open(b))[D.s, D.a]
    W = tranche_weights(score, D.s, D.a, entry_ok, S, A, H)
    R = open_to_open_simple(b) if returns is None else returns
    missing = int(((W != 0) & ~np.isfinite(R))[sessions].sum())
    R = np.where(np.isfinite(R), R, 0.0)
    Wsel, Rsel = W[sessions], R[sessions]
    out = {}
    for c in (0.0, *cost_rates):
        res = simulate(Wsel, Rsel, c)
        out[c] = res
    r0 = out[0.0]
    be = r0.gross_returns.sum() / r0.turnover.sum() if r0.turnover.sum() > 0 else np.nan
    return {c: res.net_returns for c, res in out.items()}, float(be), float(r0.turnover.mean()), missing


def closable_sessions(sessions: np.ndarray, S: int) -> np.ndarray:
    """Decision sessions whose holding period (open_{d+1} -> open_{d+2}) ends inside the sample."""
    sessions = np.sort(np.asarray(sessions))
    return sessions[sessions <= S - 3]


def permuted_returns(b: DailyBars, rng: np.random.Generator) -> np.ndarray:
    """Smoke mode: the open-to-open returns shuffled across all finite (session, asset) cells."""
    R = open_to_open_simple(b)
    ok = np.isfinite(R)
    out = np.full_like(R, np.nan)
    out[ok] = rng.permutation(R[ok])
    return out


def _next_open(b: DailyBars) -> np.ndarray:
    out = np.full(b.shape, np.nan)
    out[:-1] = b.open[1:]
    return out


# ----------------------------------------------------------------- leakage controls

def positive_control_feature(label: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A deliberately leaked feature: the label plus equal-variance noise (rank IC with the label ≈ 0.7)."""
    sd = np.nanstd(label)
    return label + rng.normal(0, sd, size=label.shape)


def shifted_reversal(b: DailyBars, D: DailyDesign) -> np.ndarray:
    """reversal_1d computed from session d+1's return (future information). Must change the IC sharply."""
    r = daily_features(b)["ret_1d"]
    fut = np.full_like(r, np.nan)
    fut[:-1] = r[1:]
    return -fut[D.s, D.a]
