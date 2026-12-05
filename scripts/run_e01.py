"""Run E01 (see docs/experiments/E01_preregistration.md).

  .venv/bin/python scripts/run_e01.py --smoke     # pipeline check on PERMUTED labels, few sessions (reveals nothing)
  .venv/bin/python scripts/run_e01.py             # the pre-registered run
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import numpy as np

from aistocks import calendar, config, io, tracking
from aistocks.stats import sharpe
from aistocks.corporate_actions import adjust_splits
from aistocks.dataset import build_design, load_events, triple_barrier
from aistocks.e01 import (bootstrap_test, cs_demean, fit_hgb, fit_ridge, holm, ic_by_session,
                          strategy_daily_returns)
from aistocks.features import compute_features
from aistocks.panel import build_panel
from aistocks.walkforward import expanding_folds

HORIZONS = (15, 30, 60, 120, "close")
RT_COST = 2e-4  # round-trip cost used for the barrier floor
INITIAL, STEP, EMBARGO, VAL_FRAC = 250, 126, 1, 0.2
MODELS = ("reversal", "momentum", "ridge", "hgb", "hgb_clf")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sessions = calendar.sessions(dt.date(2023, 4, 3), config.HOLDOUT_FIRST_SESSION - dt.timedelta(days=1))
    if args.smoke:
        sessions = sessions[:330]
    raw = adjust_splits(io.load_dev())
    panel = build_panel(raw, sessions, list(config.SYMBOLS))
    del raw
    log(f"panel {panel.shape}")
    D = build_design(panel, HORIZONS, load_events())
    A = len(D.symbols)
    rv60 = compute_features(panel)["rv_60m"]
    spy = D.symbols.index("SPY")
    cls = {h: triple_barrier(panel, h, rv60, RT_COST, ref_asset=spy)[D.s, D.k, D.a] for h in HORIZONS}
    del rv60
    log(f"design X={D.X.shape}, features={len(D.names)}")

    rng = np.random.default_rng(12345)
    if args.smoke:  # destroy all real signal before anything is evaluated
        perm = rng.permutation(len(D.s))
        D.labels = {h: v[perm] for h, v in D.labels.items()}
        cls = {h: v[perm] for h, v in cls.items()}

    folds = expanding_folds(len(sessions), 120 if args.smoke else INITIAL, 105 if args.smoke else STEP, EMBARGO, VAL_FRAC)
    i_rev, i_mom = D.names.index("ret_15m"), D.names.index("ret_since_open")
    scores = {(m, h): np.full(len(D.s), np.nan) for m in (*MODELS, "canary_ridge", "canary_hgb") for h in HORIZONS}
    selections = []

    for h in HORIZONS:
        y = D.labels[h]
        y_rel = cs_demean(y, D.t)
        for fi, f in enumerate(folds):
            tr, va, te = (np.isin(D.s, f.train), np.isin(D.s, f.val), np.isin(D.s, f.test))
            trl, val_ = tr & np.isfinite(y_rel), va & np.isfinite(y_rel)
            ctx = (D.t[val_], D.a[val_])
            scores[("reversal", h)][te] = -D.X[te, i_rev]
            scores[("momentum", h)][te] = D.X[te, i_mom]
            pred, sel = fit_ridge(D.X[trl], y_rel[trl], D.X[val_], y_rel[val_], ctx, A)
            scores[("ridge", h)][te] = pred(D.X[te]); selections.append(("ridge", h, fi, sel.params, sel.val_ic, len(sel.tried)))
            pred, sel = fit_hgb(D.X[trl], y_rel[trl], D.X[val_], y_rel[val_], ctx, A, classifier=False)
            scores[("hgb", h)][te] = pred(D.X[te]); selections.append(("hgb", h, fi, sel.params, sel.val_ic, len(sel.tried)))
            trc, vac = trl & np.isfinite(cls[h]), val_ & np.isfinite(cls[h])
            pred, sel = fit_hgb(D.X[trc], cls[h][trc], D.X[vac], y_rel[vac], (D.t[vac], D.a[vac]), A,
                                classifier=True, yva_cls=cls[h][vac])
            scores[("hgb_clf", h)][te] = pred(D.X[te]); selections.append(("hgb_clf", h, fi, sel.params, sel.val_ic, len(sel.tried)))
            if h == 60:  # leakage canary: labels permuted within the fitting data -> OOS IC must be ~0
                p_tr, p_va = rng.permutation(y_rel[trl]), rng.permutation(y_rel[val_])
                pred, _ = fit_ridge(D.X[trl], p_tr, D.X[val_], p_va, ctx, A)
                scores[("canary_ridge", h)][te] = pred(D.X[te])
                pred, _ = fit_hgb(D.X[trl], p_tr, D.X[val_], p_va, ctx, A, classifier=False)
                scores[("canary_hgb", h)][te] = pred(D.X[te])
            log(f"h={h} fold {fi + 1}/{len(folds)} done")

    # ---------------- evaluation on all out-of-sample sessions
    test_sessions = np.concatenate([f.test for f in folds])
    results, pvals = [], {}
    for (m, h), sc in scores.items():
        if np.isnan(sc).all():
            continue
        oos = np.isin(D.s, test_sessions) & np.isfinite(sc) & np.isfinite(D.labels[h])
        _, ic_s = ic_by_session(sc[oos], D.labels[h][oos], D.t[oos], D.a[oos], D.s[oos], A)
        mean, lo, hi, p = bootstrap_test(ic_s)
        econ, be, turn = strategy_daily_returns(sc[oos], D.labels[h][oos], D.s[oos], D.k[oos], D.a[oos], A, h)
        row = {"model": m, "horizon": str(h), "ic_mean": mean, "ic_lo": lo, "ic_hi": hi, "p": p,
               "n_sessions": int(np.isfinite(ic_s).sum()), "breakeven_oneway_bp": be * 1e4, "turnover_per_day": turn}
        for c, (_, daily) in econ.items():
            sr = sharpe(daily, 252)
            dm, dlo, dhi, _ = bootstrap_test(daily)
            row[f"sharpe_{c * 1e4:g}bp"] = float(sr)
            row[f"ann_ret_{c * 1e4:g}bp"] = float(dm * 252)
            row[f"ann_ret_{c * 1e4:g}bp_ci"] = [float(dlo * 252), float(dhi * 252)]
        results.append(row)
        if not m.startswith("canary"):
            pvals[(m, str(h))] = p
    adj = holm(pvals)
    for r in results:
        r["p_holm"] = adj.get((r["model"], r["horizon"]))

    tag = "E01_smoke" if args.smoke else "E01"
    out = config.ROOT / "docs/experiments" / f"{tag}_results.json"
    out.write_text(json.dumps({"results": results, "selections": [list(map(str, s)) for s in selections],
                               "n_test_sessions": int(len(test_sessions)), "folds": len(folds)}, indent=2))
    if not args.smoke:
        for r in results:
            tracking.record_run("E01", {"model": r["model"], "horizon": r["horizon"], "folds": [INITIAL, STEP, EMBARGO, VAL_FRAC]},
                                r, {"trial_id": f"E01-{r['model']}-{r['horizon']}", "horizon": r["horizon"], "model": r["model"],
                                    "metric_primary": "mean_session_rank_ic", "value": f"{r['ic_mean']:.5f}",
                                    "ci_low": f"{r['ic_lo']:.5f}", "ci_high": f"{r['ic_hi']:.5f}",
                                    "notes": f"p_holm={r['p_holm']}; breakeven={r['breakeven_oneway_bp']:.2f}bp one-way"})
    for r in sorted(results, key=lambda r: (r["horizon"], r["model"])):
        log(f"{r['model']:>13} h={r['horizon']:>5} IC={r['ic_mean']:+.4f} [{r['ic_lo']:+.4f},{r['ic_hi']:+.4f}] "
            f"p_holm={r['p_holm']} BE={r['breakeven_oneway_bp']:.2f}bp SR@1bp={r['sharpe_1bp']:+.2f}")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
