"""Run E02 (see docs/experiments/E02_preregistration.md once frozen; DRAFT until then).

  .venv/bin/python scripts/run_e02.py --smoke   # pipeline check: labels AND portfolio returns permuted (reveals nothing)
  .venv/bin/python scripts/run_e02.py           # the pre-registered run (only after the pre-registration is frozen)

Development sessions only. Saves per-row out-of-sample scores to data/processed/E02{_smoke}_oos_scores.npz.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import numpy as np

from aistocks import calendar, config, io, tracking
from aistocks.corporate_actions import SPLITS, adjust_splits
from aistocks.daily import DailyBars, build_daily
from aistocks.dataset import load_events
from aistocks.dividends import dividend_matrix, load_dividends
from aistocks.e01 import bootstrap_test, cs_demean, fit_hgb, fit_ridge, holm, ic_by_session
from aistocks.e02 import (HGB_COMMON, HGB_GRID, HGB_STAGES, HORIZONS, RIDGE_ALPHAS, DailyDesign, build_daily_design,
                          closable_sessions, permuted_returns, positive_control_feature, rule_scores, shifted_reversal,
                          strategy_daily)
from aistocks.panel import build_panel
from aistocks.stats import sharpe, stationary_bootstrap_indices
from aistocks.walkforward import expanding_folds

INITIAL, STEP, VAL_FRAC = 250, 126, 0.2
MODELS = ("reversal_1d", "reversal_5d", "ridge", "hgb")
RULES = ("reversal_1d", "reversal_5d")
COSTS = (1e-4, 2.5e-4, 5e-4)
HINDSIGHT_EXCLUDE = ("NVDA", "GOOG", "META")  # top-3 dev-period buy-and-hold total return, from prices + dividends only (scripts/e02_validate_daily_bars.py)
POSITIVE_CONTROL_MIN_IC = 0.2
SHIFT_CONTROL_MIN_ABS_CHANGE = 0.05


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def folds_for(S, H, initial=INITIAL, step=STEP, val_frac=VAL_FRAC):
    """Expanding walk-forward with an embargo of H + 1 sessions (labels span H sessions after next-open entry)."""
    return expanding_folds(S, initial, step, embargo=H + 1, val_frac=val_frac)


def per_session_ic(score, y, D: DailyDesign, rows):
    ok = rows & np.isfinite(score) & np.isfinite(y)
    return ic_by_session(score[ok], y[ok], D.s[ok], D.a[ok], D.s[ok], len(D.symbols))


def breakeven_ci(gross, turn, mean_block=10, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    be = gross.sum() / turn.sum() if turn.sum() > 0 else np.nan
    boots = []
    for _ in range(n_boot):
        i = stationary_bootstrap_indices(len(gross), mean_block, rng)
        boots.append(gross[i].sum() / turn[i].sum() if turn[i].sum() > 0 else np.nan)
    return float(be), float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))


def run(b: DailyBars, D: DailyDesign, *, smoke: bool = False, seed: int = 12345, hindsight=HINDSIGHT_EXCLUDE,
        initial=INITIAL, step=STEP, val_frac=VAL_FRAC, ridge_alphas=RIDGE_ALPHAS, hgb_grid=HGB_GRID,
        hgb_common=HGB_COMMON, hgb_stages=HGB_STAGES, horizons=HORIZONS):
    S, A = b.shape
    rng = np.random.default_rng(seed)
    labels = dict(D.labels)
    returns = None
    if smoke:  # destroy all real signal before anything is evaluated: labels for IC, returns for the portfolio
        perm = rng.permutation(len(D.s))
        labels = {H: v[perm] for H, v in labels.items()}
        returns = permuted_returns(b, rng)
    rules = rule_scores(D)
    scores = {(m, H): np.full(len(D.s), np.nan) for m in (*MODELS, "canary_ridge", "canary_hgb", "positive_control",
                                                           "shift_control") for H in horizons}
    selections, test_sessions = [], {}
    for H in horizons:
        y = labels[H]
        y_rel = cs_demean(y, D.t)
        folds = folds_for(S, H, initial, step, val_frac)
        test_sessions[H] = np.concatenate([f.test for f in folds])
        for fi, f in enumerate(folds):
            tr, va, te = (np.isin(D.s, f.train), np.isin(D.s, f.val), np.isin(D.s, f.test))
            trl, val_ = tr & np.isfinite(y_rel), va & np.isfinite(y_rel)
            ctx = (D.t[val_], D.a[val_])
            for r in RULES:
                scores[(r, H)][te] = rules[r][te]
            pred, sel = fit_ridge(D.X[trl], y_rel[trl], D.X[val_], y_rel[val_], ctx, A, alphas=ridge_alphas)
            scores[("ridge", H)][te] = pred(D.X[te]); selections.append(("ridge", H, fi, sel.params, sel.val_ic))
            pred, sel = fit_hgb(D.X[trl], y_rel[trl], D.X[val_], y_rel[val_], ctx, A, classifier=False,
                                grid=hgb_grid, common=hgb_common, stages_kept=hgb_stages)
            scores[("hgb", H)][te] = pred(D.X[te]); selections.append(("hgb", H, fi, sel.params, sel.val_ic))
            if H == horizons[0]:
                p_tr, p_va = rng.permutation(y_rel[trl]), rng.permutation(y_rel[val_])
                pred, _ = fit_ridge(D.X[trl], p_tr, D.X[val_], p_va, ctx, A, alphas=ridge_alphas)
                scores[("canary_ridge", H)][te] = pred(D.X[te])
                pred, _ = fit_hgb(D.X[trl], p_tr, D.X[val_], p_va, ctx, A, classifier=False,
                                  grid=hgb_grid, common=hgb_common, stages_kept=hgb_stages)
                scores[("canary_hgb", H)][te] = pred(D.X[te])
                leak = positive_control_feature(y_rel, rng)
                Xl = np.column_stack([np.nan_to_num(D.X), np.nan_to_num(leak)])
                pred, _ = fit_ridge(Xl[trl], y_rel[trl], Xl[val_], y_rel[val_], ctx, A, alphas=ridge_alphas)
                scores[("positive_control", H)][te] = pred(Xl[te])
                scores[("shift_control", H)][te] = shifted_reversal(b, D)[te]
            log(f"H={H} fold {fi + 1}/{len(folds)}")

    results, pvals, per_sess, controls = [], {}, {}, {}
    for H in horizons:
        oos = np.isin(D.s, test_sessions[H])
        same_rows = oos & np.isfinite(labels[H])
        for m in MODELS:
            same_rows &= np.isfinite(scores[(m, H)])
        for m in (*MODELS, "canary_ridge", "canary_hgb", "positive_control", "shift_control"):
            sc = scores[(m, H)]
            if np.isnan(sc).all():
                continue
            rows = same_rows & np.isfinite(sc)
            us, ic_s = per_session_ic(sc, labels[H], D, rows)
            per_sess[(m, H)] = dict(zip(us.tolist(), ic_s.tolist()))
            mean, lo, hi, p = bootstrap_test(ic_s)
            row = {"model": m, "horizon": H, "ic_mean": mean, "ic_lo": lo, "ic_hi": hi, "p": p,
                   "n_sessions": int(np.isfinite(ic_s).sum()), "n_rows": int(rows.sum())}
            if m in MODELS:
                sess = closable_sessions(test_sessions[H], S)
                net, be, turn, missing = strategy_daily(sc, D, b, H, sess, COSTS, returns=returns)
                r0 = strategy_daily_gross_turn(sc, D, b, H, sess, returns=returns)
                be, be_lo, be_hi = breakeven_ci(*r0)
                row.update(breakeven_oneway_bp=be * 1e4, breakeven_ci_bp=[be_lo * 1e4, be_hi * 1e4],
                           turnover_per_day=turn, missing_period_returns=missing)
                for c, daily in net.items():
                    dm, dlo, dhi, _ = bootstrap_test(daily)
                    row[f"sharpe_{c * 1e4:g}bp"] = sharpe(daily, 252)
                    row[f"ann_ret_{c * 1e4:g}bp_arith"] = dm * 252
                    row[f"ann_ret_{c * 1e4:g}bp_ci"] = [dlo * 252, dhi * 252]
                pvals[(m, H)] = p
            else:
                controls[(m, H)] = row
            results.append(row)
    adj = holm(pvals)
    for r in results:
        r["p_holm"] = adj.get((r["model"], r["horizon"]))

    # controls verdict
    ref = {(r["model"], r["horizon"]): r for r in results}
    H0 = horizons[0]
    validity = {
        "canary_ridge_ci_includes_0": ref[("canary_ridge", H0)]["ic_lo"] <= 0 <= ref[("canary_ridge", H0)]["ic_hi"],
        "canary_hgb_ci_includes_0": ref[("canary_hgb", H0)]["ic_lo"] <= 0 <= ref[("canary_hgb", H0)]["ic_hi"],
        "positive_control_ic_gt_min": ref[("positive_control", H0)]["ic_mean"] > POSITIVE_CONTROL_MIN_IC,
        # under permuted labels no information relates to the label, so the shift control cannot fire: N/A in smoke mode
        "shift_control_changes_ic": None if smoke else
        abs(ref[("shift_control", H0)]["ic_mean"] - ref[("reversal_1d", H0)]["ic_mean"]) > SHIFT_CONTROL_MIN_ABS_CHANGE,
    }
    validity["run_valid"] = all(v for v in validity.values() if v is not None)

    # learned vs better rule (paired, same rows)
    paired = []
    for H in horizons:
        base = max(RULES, key=lambda r: ref[(r, H)]["ic_mean"])
        for m in ("ridge", "hgb"):
            common = sorted(set(per_sess[(m, H)]) & set(per_sess[(base, H)]))
            d = np.array([per_sess[(m, H)][s] - per_sess[(base, H)][s] for s in common])
            mean, lo, hi, p = bootstrap_test(d[np.isfinite(d)])
            paired.append({"horizon": H, "learned": m, "baseline": base, "mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "p": p})

    # hindsight check for anything meeting the economic criterion
    hind = []
    excl = np.isin(D.a, [D.symbols.index(x) for x in hindsight if x in D.symbols])
    for r in results:
        if r["model"] in MODELS and r["p_holm"] is not None and r["p_holm"] < 0.05 and r["breakeven_oneway_bp"] >= 5 \
                and r["ann_ret_2.5bp_ci"][0] > 0:
            sc = np.where(excl, np.nan, scores[(r["model"], r["horizon"])])
            net, be, _, _ = strategy_daily(sc, D, b, r["horizon"], closable_sessions(test_sessions[r["horizon"]], S), COSTS,
                                           returns=returns)
            hind.append({"model": r["model"], "horizon": r["horizon"], "excluded": list(hindsight),
                         "ann_ret_2.5bp_arith": float(net[2.5e-4].mean() * 252), "breakeven_oneway_bp": be * 1e4})
    return {"results": results, "validity": validity, "paired": paired, "hindsight_check": hind,
            "selections": [list(map(str, s)) for s in selections],
            "n_test_sessions": {str(H): int(len(v)) for H, v in test_sessions.items()}}, scores, test_sessions


def strategy_daily_gross_turn(score, D, b, H, sessions, returns=None):
    """Per-day gross return and turnover at zero cost (for the break-even bootstrap)."""
    from aistocks.accounting import simulate
    from aistocks.daily import open_to_open_simple
    from aistocks.e02 import _next_open, tranche_weights
    S, A = b.shape
    entry_ok = np.isfinite(_next_open(b))[D.s, D.a]
    W = tranche_weights(score, D.s, D.a, entry_ok, S, A, H)
    R = np.nan_to_num(open_to_open_simple(b) if returns is None else returns)
    res = simulate(W[sessions], R[sessions], 0.0)
    return res.gross_returns, res.turnover


def load_dev_daily():
    sessions = calendar.sessions(dt.date(2023, 4, 3), config.HOLDOUT_FIRST_SESSION - dt.timedelta(days=1))
    panel = build_panel(adjust_splits(io.load_dev()), sessions, list(config.SYMBOLS))
    div = dividend_matrix(panel.dates, panel.symbols, load_dividends())
    split_ex = np.zeros(div.shape, bool)
    di = {d: i for i, d in enumerate(panel.dates)}
    for sp in SPLITS:
        if sp.ex_date in di:
            split_ex[di[sp.ex_date], panel.symbols.index(sp.symbol)] = True
    return build_daily(panel, div, split_ex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    b = load_dev_daily()
    D = build_daily_design(b, load_events())
    log(f"daily bars {b.shape}, design {D.X.shape}")
    out, scores, test_sessions = run(b, D, smoke=args.smoke)
    tag = "E02_smoke" if args.smoke else "E02"
    np.savez_compressed(config.ROOT / f"data/processed/{tag}_oos_scores.npz", s=D.s, a=D.a,
                        **{f"label_{H}": v for H, v in D.labels.items()},
                        **{f"score_{m}_{H}": v for (m, H), v in scores.items()})
    path = config.ROOT / "docs/experiments" / f"{tag}_results.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    log(f"validity: {out['validity']}")
    if not args.smoke:  # all trials are logged; validity is recorded with each
        for r in out["results"]:
            tracking.record_run("E02", {"model": r["model"], "horizon": r["horizon"], "folds": [INITIAL, STEP, VAL_FRAC]}, r,
                                {"trial_id": f"E02-{r['model']}-{r['horizon']}", "horizon": r["horizon"], "model": r["model"],
                                 "metric_primary": "mean_session_rank_ic", "value": f"{r['ic_mean']:.5f}",
                                 "ci_low": f"{r['ic_lo']:.5f}", "ci_high": f"{r['ic_hi']:.5f}",
                                 "notes": f"p_holm={r['p_holm']}; run_valid={out['validity']['run_valid']}"})
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
