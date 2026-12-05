"""Portfolio accounting with proportional transaction costs.

Discrete periods t = 0..T-1. At the start of period t the portfolio is rebalanced from its
drifted holdings to target weights w[t] (fractions of current equity; negative = short; the
remainder 1 - sum(w) is cash earning 0). Cost = cost_rate * sum|traded dollars|. Then each asset
earns simple return r[t]. Costs are charged on the pre-trade equity.

cost_rate is one-way, as a fraction (e.g. 1 bp per side = 1e-4).
Set w[t] = 0 to flatten (e.g. at a session close); that trade is charged like any other.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimResult:
    equity: np.ndarray  # (T+1,) starting at 1.0
    net_returns: np.ndarray  # (T,)
    gross_returns: np.ndarray  # (T,) returns before costs (same trades)
    turnover: np.ndarray  # (T,) traded dollars / pre-trade equity
    costs: np.ndarray  # (T,) cost / pre-trade equity


def simulate(weights: np.ndarray, simple_returns: np.ndarray, cost_rate: float, initial_weights=None) -> SimResult:
    w = np.asarray(weights, dtype=np.float64)
    r = np.asarray(simple_returns, dtype=np.float64)
    if w.shape != r.shape or w.ndim != 2:
        raise ValueError("weights and returns must both be (T, A)")
    if not np.all(np.isfinite(w)) or not np.all(np.isfinite(r)):
        raise ValueError("non-finite weights or returns (mask missing assets with weight 0, return 0)")
    if cost_rate < 0:
        raise ValueError("cost_rate must be >= 0")
    T, A = w.shape
    held = np.zeros(A) if initial_weights is None else np.asarray(initial_weights, dtype=np.float64)
    equity = np.empty(T + 1)
    equity[0] = 1.0
    net, gross, turn, costs = (np.empty(T) for _ in range(4))
    E = 1.0
    for t in range(T):
        target = w[t] * E  # dollars
        traded = np.abs(target - held).sum()
        cost = cost_rate * traded
        pnl = float(target @ r[t])
        turn[t], costs[t] = traded / E, cost / E
        gross[t] = pnl / E
        E_new = E - cost + pnl
        net[t] = E_new / E - 1.0
        held = target * (1.0 + r[t])
        E = E_new
        equity[t + 1] = E
    return SimResult(equity, net, gross, turn, costs)


def breakeven_cost_rate(weights: np.ndarray, simple_returns: np.ndarray) -> float:
    """One-way cost rate at which total net P&L ~ 0, to first order: sum(gross pnl) / sum(turnover)."""
    res = simulate(weights, simple_returns, 0.0)
    tot_turn = res.turnover.sum()
    return float(res.gross_returns.sum() / tot_turn) if tot_turn > 0 else float("nan")
