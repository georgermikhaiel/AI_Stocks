"""F01/H01 power inputs, recorded (development data and holdout CALENDAR only; no holdout prices).

  PYTHONPATH=src .venv/bin/python scripts/forward/power_inputs.py

1. Dev earnings rows: per-event and per-session (clustered) QLIKE reduction har -> harx (E03/E04 saved forecasts).
2. H01 power: one-sample t-test on per-session mean reductions, n = number of distinct holdout earnings sessions, effect
   at 1, 1/2, 1/4 of the dev session-level mean (dev session-level SD).
3. F01 per-category power with the fixed multipliers (exp of the all-dev earnings and FOMC coefficients): per-flag QLIKE gain of multiplying the harx forecast by m when the
   flag is a hit (true variance ratio m) or a miss (ratio 1), with realised noise drawn from dev tv/F_harx on
   non-event rows; flags needed for 80% power (two-sided 5%), by hit rate.
Writes docs/experiments/F01_power_inputs.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import nct, t as tdist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_e03  # noqa: E402
from aistocks import config  # noqa: E402
from aistocks.e03 import qlike  # noqa: E402
from aistocks.e04 import event_inputs  # noqa: E402

OUT = ROOT / "docs/experiments/F01_power_inputs.json"
_COEF = json.loads((ROOT / "docs/experiments/F01_harx_coefficients.json").read_text())["H1"]["harx"]
MULT = {"calendar_miss": float(np.exp(_COEF["earnings"])), "material_unscheduled": float(np.exp(_COEF["fomc"]))}
DESIGN_EFFECT = 1.5  # assumed inflation for flags clustered on the same session (to be replaced by the pilot's value)
HIT_RATES = (0.4, 0.5, 0.6, 0.8, 1.0)
Z = 1.959964 + 0.841621


def t_power(mean, sd, n, alpha=0.05):
    ncp = mean / sd * np.sqrt(n)
    crit = tdist.ppf(1 - alpha / 2, n - 1)
    return float(1 - nct.cdf(crit, n - 1, ncp) + nct.cdf(-crit, n - 1, ncp))


def main():
    v, D = run_e03.load_dev_vol()
    z3 = np.load(config.ROOT / "data/processed/E03_oos_forecasts.npz")
    z4 = np.load(config.ROOT / "data/processed/E04_oos_forecasts.npz")
    tv = np.exp(z3["target_1"])
    earn = event_inputs(v, 1)[:, 0] > 0
    E = event_inputs(v, 1)
    noevent = (E.sum(axis=1) == 0)
    fin = np.isfinite(tv) & np.isfinite(z3["F_har_1"]) & np.isfinite(z4["F_harx_1"])
    r = fin & earn
    d = qlike(tv, z3["F_har_1"])[r] - qlike(tv, z4["F_harx_1"])[r]
    s = D.s[r]
    us = np.unique(s)
    ds = np.array([d[s == u].mean() for u in us])
    out = {"dev_earnings_rows": {"n_events": int(r.sum()), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                                 "median": float(np.median(d)), "share_harx_better": float((d > 0).mean())},
           "dev_earnings_sessions": {"n_sessions": int(len(us)), "mean": float(ds.mean()), "sd": float(ds.std(ddof=1))}}

    cal = pl.read_csv(config.ROOT / "data/events/earnings_holdout_calendar.csv")
    n_sess = cal["session"].n_unique()
    out["H01"] = {"n_events": cal.height, "n_sessions": n_sess, "test": "one-sample t on per-session mean reduction",
                  "power": {f"{f:g}x dev effect": t_power(f * ds.mean(), ds.std(ddof=1), n_sess) for f in (1, 0.5, 0.25)}}

    u = (tv / z4["F_harx_1"])[fin & noevent]  # realised / forecast variance on ordinary rows
    u = u[np.isfinite(u)]
    out["dev_noevent_tv_over_F"] = {"n": int(len(u)), "mean": float(u.mean()), "sd": float(u.std(ddof=1))}
    cats = {}
    for cat, m in MULT.items():
        hit = (m * u) * (1 - 1 / m) - np.log(m)  # gain L(F) - L(mF) when true ratio is m*u
        miss = u * (1 - 1 / m) - np.log(m)
        rows = {}
        for h in HIT_RATES:
            mu = h * hit.mean() + (1 - h) * miss.mean()
            var = h * hit.var() + (1 - h) * miss.var() + h * (1 - h) * (hit.mean() - miss.mean()) ** 2
            n = (Z * np.sqrt(var) / mu) ** 2 if mu > 0 else None
            rows[str(h)] = {"mean_gain_per_flag": float(mu), "sd": float(np.sqrt(var)),
                            "flags_for_80pct_power": float(n) if n else None,
                            "flags_with_design_effect": float(n * DESIGN_EFFECT) if n else None}
        brk = -miss.mean() / (hit.mean() - miss.mean())
        cats[cat] = {"multiplier": m, "gain_if_hit": float(hit.mean()), "gain_if_miss": float(miss.mean()),
                     "break_even_hit_rate": float(brk), "by_hit_rate": rows}
    out["F01_per_category"] = cats
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("dev_earnings_rows", "dev_earnings_sessions", "H01", "dev_noevent_tv_over_F")}, indent=1))
    for cat, c in cats.items():
        print(cat, "hit", round(c["gain_if_hit"], 3), "miss", round(c["gain_if_miss"], 3), "break-even", round(c["break_even_hit_rate"], 2),
              {h: (round(x["flags_with_design_effect"]) if x["flags_with_design_effect"] else None) for h, x in c["by_hit_rate"].items()})


if __name__ == "__main__":
    main()
