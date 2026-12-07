"""E01 post-hoc diagnostic (NOT a pre-registered test): is the reversal IC a mechanical artifact?

Variants of score = -ret_15m on the same 569 OOS sessions as E01:
  base       : -ret_15m at the decision slot k (as in E01)
  skip1/skip5: the 15-minute window ends 1 / 5 minutes before k (kills bid-ask bounce on the shared close)
  fresh      : only rows where the asset's last bar is fresh (staleness == 0)
  no_gappy   : drop DIA, XLRE, EEM, COST (coverage < 95%)
  etf_only / stock_only : universe halves

  .venv/bin/python scripts/e01_reversal_robustness.py
"""
from __future__ import annotations

import json

import numpy as np

from aistocks import calendar, config, io
from aistocks.corporate_actions import adjust_splits
from aistocks.dataset import build_design, grid_slots, load_events
from aistocks.e01 import bootstrap_test, ic_by_session
from aistocks.features import _lag
from aistocks.panel import build_panel, ffill_close

INITIAL = 250
HORIZONS = (15, 60, "close")
GAPPY = ("DIA", "XLRE", "EEM", "COST")


def main():
    import datetime as dt
    sessions = calendar.sessions(dt.date(2023, 4, 3), config.HOLDOUT_FIRST_SESSION - dt.timedelta(days=1))
    panel = build_panel(adjust_splits(io.load_dev()), sessions, list(config.SYMBOLS))
    D = build_design(panel, HORIZONS, load_events())
    A = len(D.symbols)
    cff, stale = ffill_close(panel)
    logc = np.log(cff)
    grid = grid_slots()
    assert (np.unique(D.k) == grid[np.isin(grid, D.k)]).all()

    def at_rows(x):  # (S, M, A) -> design rows
        return x[D.s, D.k, D.a]

    scores = {"base": -at_rows(logc - _lag(logc, 15))}
    for g in (1, 5):
        scores[f"skip{g}"] = -at_rows(_lag(logc, g) - _lag(logc, 15 + g))
    st = at_rows(stale)
    etfs = {i for i, sym in enumerate(D.symbols) if sym.startswith("XL") or sym in ("SPY", "QQQ", "IWM", "DIA", "EEM", "TLT", "GLD", "EFA", "HYG", "LQD")}
    masks = {
        "all": np.ones(len(D.s), bool),
        "fresh": st == 0,
        "no_gappy": ~np.isin(D.a, [D.symbols.index(x) for x in GAPPY if x in D.symbols]),
        "etf_only": np.isin(D.a, list(etfs)),
        "stock_only": ~np.isin(D.a, list(etfs)),
    }
    oos = D.s >= INITIAL
    out = []
    for h in HORIZONS:
        y = D.labels[h]
        combos = [(sc, "all") for sc in scores] + [("base", m) for m in masks if m != "all"]
        for sc_name, m_name in combos:
            sc = scores[sc_name]
            ok = oos & masks[m_name] & np.isfinite(sc) & np.isfinite(y)
            _, ic_s = ic_by_session(sc[ok], y[ok], D.t[ok], D.a[ok], D.s[ok], A)
            mean, lo, hi, p = bootstrap_test(ic_s)
            row = dict(horizon=str(h), score=sc_name, subset=m_name, ic=mean, lo=lo, hi=hi, p=p,
                       n_assets=int(len(np.unique(D.a[ok]))), n_sessions=int(np.isfinite(ic_s).sum()))
            out.append(row)
            print(f"h={h!s:>5} {sc_name:>6} {m_name:>10} A={row['n_assets']:>2} IC={mean:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.4f}", flush=True)
    print("ETFs:", sorted(D.symbols[i] for i in etfs))
    path = config.ROOT / "docs/experiments/E01_reversal_robustness.json"
    path.write_text(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
