"""H01: one-shot holdout check — does frozen HAR-X beat frozen per-asset HAR on earnings sessions, under the
historical (8-K) earnings calendar? See docs/experiments/H01_*.md.

Dry run (pipeline check on the LAST 90 DEVELOPMENT sessions; in-sample for the coefficients, so not evidence):
  PYTHONPATH=src .venv/bin/python scripts/run_h01.py --dev-dry-run
The real run needs the owner's approval recorded in data/HOLDOUT_UNLOCK_APPROVAL.txt (aistocks.io.load_holdout
enforces it) and the frozen pre-registration:
  PYTHONPATH=src .venv/bin/python scripts/run_h01.py --holdout

Nothing is fitted. Forecast for session t uses realised variance through t-1 and the event flags of t.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import t as tdist, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "forward"))
from aistocks import calendar, config, forward as fw, timestamping as ts  # noqa: E402
from aistocks.dataset import load_events  # noqa: E402
from aistocks.e03 import Z50, Z90, coverage, paired_bootstrap, session_rel_improvement  # noqa: E402

PREREG = ROOT / "docs/experiments/H01_preregistration.md"
HOLDOUT_CAL = ROOT / "data/events/earnings_holdout_calendar.csv"
N_HOLDOUT = 90


def evaluate(dates, symbols, rv2, first_target: int, earnings: set, events, coef, resid_sd, seed=0) -> dict:
    """Score sessions dates[first_target:] (each forecast from rows < t). `earnings` = {(symbol, session date)}."""
    S, A = rv2.shape
    L = {"har": [], "harx": []}
    rows, cov = [], []
    for t in range(first_target, S):
        H3 = fw.har3_asof(rv2[:t])
        earn = np.array([float((s, dates[t]) in earnings) for s in symbols])
        E = fw.event_matrix(dates[t], symbols, earn, events)
        F = fw.forecasts(H3, E, coef, symbols)
        q = fw.score(rv2[t], F)
        for k in L:
            L[k].append(q[k])
        rows.append(earn)
        with np.errstate(divide="ignore", invalid="ignore"):
            cov.append((np.log(rv2[t]) - (np.log(F["harx"] / coef["harx"]["smear"]))) / resid_sd)
    Lh, Lx, earn = np.array(L["har"]), np.array(L["harx"]), np.array(rows)
    diff = Lh - Lx  # (T, A) positive = harx better
    sess = [i for i in range(len(earn)) if earn[i].any()]
    per_sess = np.array([np.nanmean(diff[i][earn[i] > 0]) for i in sess])
    per_sess = per_sess[np.isfinite(per_sess)]
    n = len(per_sess)
    mean, sd = float(per_sess.mean()), float(per_sess.std(ddof=1)) if n > 1 else float("nan")
    tstat = mean / (sd / np.sqrt(n)) if n > 1 and sd > 0 else float("nan")
    p = float(2 * tdist.sf(abs(tstat), n - 1)) if np.isfinite(tstat) else float("nan")
    w = wilcoxon(per_sess) if n >= 6 else None
    # session block bootstrap of the per-session mean (sessions in time order)
    bs = paired_bootstrap(per_sess, np.zeros(n), mean_block=2, n_boot=2000, seed=seed)
    xm, hm = np.nanmean(Lx, axis=1), np.nanmean(Lh, axis=1)
    rel = session_rel_improvement(hm, xm)
    z = np.concatenate([c[np.isfinite(c)] for c in cov])
    earn_z = np.concatenate([c[(e > 0) & np.isfinite(c)] for c, e in zip(cov, earn)]) if earn.any() else np.array([])
    return {
        "n_target_sessions": int(len(Lh)), "n_earnings_events": int(earn.sum()), "n_earnings_sessions": n,
        "primary": {"mean_reduction": mean, "sd": sd, "t": float(tstat), "p_two_sided": p,
                    "success": bool(np.isfinite(p) and mean > 0 and p < 0.05)},
        "secondary": {
            "wilcoxon_p": float(w.pvalue) if w is not None else None,
            "bootstrap_ci_mean": [bs["lo"], bs["hi"]] if isinstance(bs, dict) and "lo" in bs else bs,
            "share_sessions_harx_better": float((per_sess > 0).mean()) if n else None,
            "all_sessions_median_rel_qlike_harx_vs_har": float(np.nanmedian(rel)),
            "harx_coverage_all": coverage(z), "harx_coverage_earnings": coverage(earn_z) if len(earn_z) else None},
    }


def holdout_rv2():
    """Realised variance of the 90 holdout sessions (regular-session bars only). Raises unless the owner's approval is
    recorded (aistocks.io.load_holdout)."""
    from aistocks import io
    from aistocks.corporate_actions import adjust_splits
    from aistocks.panel import build_panel
    from aistocks.volatility import realised_variance
    df = io.load_holdout()
    sess = calendar.sessions(config.HOLDOUT_FIRST_SESSION, dt.date(2026, 11, 13))
    panel = build_panel(adjust_splits(df), sess, list(config.SYMBOLS))
    if len(panel.dates) != N_HOLDOUT:
        raise RuntimeError(f"holdout has {len(panel.dates)} sessions, expected {N_HOLDOUT}")
    return list(panel.dates), list(panel.symbols), realised_variance(panel)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dev-dry-run", action="store_true")
    g.add_argument("--holdout", action="store_true")
    a = ap.parse_args()
    import data_source
    coef = fw.load_coefficients()
    resid_sd = coef["harx_resid_sd_log"]
    events = load_events()
    dev = data_source.replay()
    if a.dev_dry_run:
        dates, symbols, rv2 = dev.dates, dev.symbols, dev.rv2
        first = len(dates) - N_HOLDOUT
        e = pl.read_csv(ROOT / "data/events/earnings.csv")
        earnings = {(r["symbol"], dt.date.fromisoformat(r["session"])) for r in e.iter_rows(named=True)}
        label, out = "DEV DRY RUN (last 90 development sessions; in-sample coefficients, not evidence)", \
            ROOT / "docs/experiments/H01_dev_dry_run.json"
    else:
        if not PREREG.exists() or "FROZEN" not in PREREG.read_text():
            sys.exit("H01 pre-registration is not frozen")
        info = json.loads(PREREG.with_suffix(".lock.json").read_text())
        if ts.sha256_file(HOLDOUT_CAL) != info["holdout_calendar_sha256"]:
            sys.exit("holdout calendar changed since freezing")
        if ts.sha256_file(fw.COEF_FILE) != info["coefficients_sha256"]:
            sys.exit("coefficients changed since freezing")
        hd, hs, hr = holdout_rv2()
        if hs != dev.symbols:
            sys.exit("symbol mismatch")
        dates, symbols = dev.dates[-22:] + hd, dev.symbols
        rv2 = np.vstack([dev.rv2[-22:], hr])
        first = 22
        e = pl.read_csv(HOLDOUT_CAL)
        earnings = {(r["symbol"], dt.date.fromisoformat(r["session"])) for r in e.iter_rows(named=True)}
        label, out = "HOLDOUT (one-shot)", ROOT / "docs/experiments/H01_results.json"
    res = evaluate(dates, symbols, rv2, first, earnings, events, coef, resid_sd)
    res["mode"] = label
    res["first_target"], res["last_target"] = str(dates[first]), str(dates[-1])
    out.write_text(json.dumps(res, indent=2, default=float))
    print(label)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
