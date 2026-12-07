"""Independent check of the dividend table against the price feed (development data only).

If the feed is NOT dividend-adjusted, the overnight return into the ex-date, relative to the cross-sectional median
of assets without an ex-date that day, should fall by about the dividend yield D / prev_close: slope ≈ 1 when the
relative overnight return is regressed on −yield. If the feed WERE dividend-adjusted, the slope would be ≈ 0, and adding
dividend cash to returns would double-count. Placebos put the same yields one session before and after the ex-date
(slope ≈ 0 expected); a one-day date error would move the slope there.

Also flags feed-coverage gaps at each ex-date: previous close stale (last bar earlier than the final slot) or
ex-date first print late (> 5 minutes after the open), or missing.

  .venv/bin/python scripts/corporate_actions/validate_dividends_against_feed.py
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl

from aistocks import calendar, config, io
from aistocks.corporate_actions import adjust_splits
from aistocks.features import first_open, last_close
from aistocks.panel import build_panel, ffill_close

ETF = {"SPY", "QQQ", "IWM", "DIA", "EEM"} | {s for s in config.SYMBOLS if s.startswith("XL")}


def ols_slope(x, y):
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return float(beta[1]), float(se), int(len(y))


def main():
    sessions = calendar.sessions(dt.date(2023, 4, 3), config.HOLDOUT_FIRST_SESSION - dt.timedelta(days=1))
    p = build_panel(adjust_splits(io.load_dev()), sessions, list(config.SYMBOLS))
    cff, _ = ffill_close(p)
    fo, fo_slot = first_open(p)
    lc = last_close(p, cff)
    S, M, A = p.shape
    last_obs_slot = np.where(p.observed.any(axis=1), M - 1 - p.observed[:, ::-1, :].argmax(axis=1), -1)
    on = np.full((S, A), np.nan)
    on[1:] = np.log(fo[1:] / lc[:-1])  # overnight log return into session s

    div = pl.read_csv(config.ROOT / "data/events/dividends.csv").with_columns(pl.col("ex_date").str.to_date())
    di = {d: i for i, d in enumerate(p.dates)}
    ai = {s: i for i, s in enumerate(p.symbols)}
    Y = np.zeros((S, A))  # dividend yield on the ex-date session
    src = {}
    flags = []
    for r in div.iter_rows(named=True):
        s, a = di.get(r["ex_date"]), ai[r["symbol"]]
        if s is None:
            flags.append({"symbol": r["symbol"], "ex_date": str(r["ex_date"]), "issue": "ex-date not a dev session"}); continue
        if s == 0:
            flags.append({"symbol": r["symbol"], "ex_date": str(r["ex_date"]), "issue": "first dev session (no prior close)"}); continue
        Y[s, a] += r["amount_adj"] / lc[s - 1, a]
        src[(s, a)] = r["source"]
        issues = []
        if not np.isfinite(fo[s, a]):
            issues.append("no bars on ex-date")
        elif fo_slot[s, a] > 5:
            issues.append(f"first ex-date print at +{int(fo_slot[s, a])} min")
        if last_obs_slot[s - 1, a] < p.n_bars[s - 1] - 1:
            issues.append(f"previous close stale (last bar {int(p.n_bars[s - 1] - 1 - last_obs_slot[s - 1, a])} min before close)")
        if issues:
            flags.append({"symbol": r["symbol"], "ex_date": str(r["ex_date"]), "issue": "; ".join(issues),
                          "yield_bp": round(1e4 * Y[s, a], 1)})

    has_ex = Y > 0
    ref = np.where(has_ex, np.nan, on)
    with np.errstate(all="ignore"):
        rel = on - np.nanmedian(ref, axis=1, keepdims=True)

    def fit(mask_fn, shift=0):
        xs, ys = [], []
        for (s, a) in src:
            if not mask_fn(s, a):
                continue
            t = s + shift
            if 1 <= t < S and np.isfinite(rel[t, a]) and not (shift and has_ex[t, a]):
                xs.append(-Y[s, a]); ys.append(rel[t, a])
        return ols_slope(np.array(xs), np.array(ys)) if len(xs) > 5 else (np.nan, np.nan, len(xs))

    groups = {
        "all": lambda s, a: True,
        "two-source (nasdaq+yahoo)": lambda s, a: src[(s, a)] != "yahoo",
        "single-source ETFs": lambda s, a: src[(s, a)] == "yahoo" and p.symbols[a] in ETF,
        "single-source stocks": lambda s, a: src[(s, a)] == "yahoo" and p.symbols[a] not in ETF,
    }
    out = {"groups": {}, "per_symbol": {}, "coverage_flags": flags}
    for g, fn in groups.items():
        out["groups"][g] = {f"shift_{k}": dict(zip(("slope", "se", "n"), fit(fn, k))) for k in (-1, 0, 1)}
        r0 = out["groups"][g]["shift_0"]
        print(f"{g:28} slope(ex-date)={r0['slope']:+.2f}±{r0['se']:.2f} n={r0['n']:>3} | "
              f"placebo −1: {out['groups'][g]['shift_-1']['slope']:+.2f}±{out['groups'][g]['shift_-1']['se']:.2f} | "
              f"+1: {out['groups'][g]['shift_1']['slope']:+.2f}±{out['groups'][g]['shift_1']['se']:.2f}")
    print("\nper symbol: mean relative overnight return on ex-dates vs mean −yield (bp)")
    for sym in config.SYMBOLS:
        a = ai[sym]
        ss = [s for (s, aa) in src if aa == a and np.isfinite(rel[s, a])]
        if not ss:
            continue
        r_ex = np.array([rel[s, a] for s in ss]); y = np.array([Y[s, a] for s in ss])
        se = np.nanstd(rel[1:, a][~has_ex[1:, a]]) / np.sqrt(len(ss))
        out["per_symbol"][sym] = {"n": len(ss), "mean_rel_bp": 1e4 * r_ex.mean(), "mean_minus_yield_bp": -1e4 * y.mean(),
                                  "se_bp": 1e4 * se, "source": src[(ss[0], a)]}
        z_adj = (r_ex.mean() + y.mean()) / se  # ≈0 if unadjusted feed
        z_zero = r_ex.mean() / se              # ≈0 if adjusted feed
        out["per_symbol"][sym].update(z_if_unadjusted=z_adj, z_if_adjusted=z_zero)
        print(f"  {sym:5} n={len(ss):2} rel={1e4*r_ex.mean():+6.1f} −yield={-1e4*y.mean():+6.1f} se={1e4*se:4.1f} "
              f"z(unadj)={z_adj:+.1f} z(adj)={z_zero:+.1f}  [{src[(ss[0], a)]}]")
    print(f"\ncoverage flags: {len(flags)}")
    for f in flags:
        print("  ", f)
    path = config.ROOT / "docs/experiments/dividend_feed_validation.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main()
