"""Run E03 (see docs/experiments/E03_preregistration.md once frozen; DRAFT until then).

  .venv/bin/python scripts/run_e03.py --power   # prerequisite 5: SE of a baseline difference (ewma - rw); no learned model
  .venv/bin/python scripts/run_e03.py --smoke   # pipeline check: targets AND every realised quantity used in a
                                                # secondary metric are permuted (reveals nothing)
  .venv/bin/python scripts/run_e03.py           # the pre-registered run (only after the pre-registration is frozen)

Development sessions only. Saves per-row out-of-sample forecasts to data/processed/E03{_smoke}_oos_forecasts.npz.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.stats import norm

from aistocks import calendar, config, io, tracking
from aistocks.corporate_actions import SPLITS, adjust_splits
from aistocks.daily import build_daily
from aistocks.dataset import load_events
from aistocks.dividends import dividend_matrix, load_dividends
from aistocks.e01 import holm
from aistocks.e03 import (ETFS, EWMA_LAMBDA, ewma, paired_median, session_rel_improvement, HGB_COMMON, HGB_GRID, HGB_STAGES, HORIZONS, RIDGE_ALPHAS, VolData,
                          VolDesign, baseline_forecasts, build_vol_design, coverage, dev_session_range, fit_har,
                          fit_hgb_q, fit_ridge_q, har_cube, load_earnings, month_index, paired_bootstrap,
                          permute_finite, qlike, risk_targeting_rmse, scaling_factor, session_means, shifted_har,
                          sq_err, vol_data)
from aistocks.panel import build_panel
from aistocks.stats import stationary_bootstrap_indices
from aistocks.volatility import target_variance
from aistocks.walkforward import expanding_folds

INITIAL, STEP, VAL_FRAC = 250, 126, 0.2
MODELS = ("rw", "ewma", "har", "har_pooled", "ridge", "hgb")
LEARNED = ("ridge", "hgb")
CONTROLS = ("canary_ridge", "canary_hgb", "grand_mean", "planted", "shift")
MATERIAL_REL = 0.03
PLANTED_MIN_REL = 0.30
SHIFT_MIN_REL = 0.20
TARGET_VOL = 0.10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def folds_for(S, H, initial=INITIAL, step=STEP, val_frac=VAL_FRAC):
    """Expanding walk-forward; embargo of H + 1 sessions between train | validation | test."""
    return expanding_folds(S, initial, step, embargo=H + 1, val_frac=val_frac)


def har_residual_sd(H3, y, rows) -> float:
    """SD of pooled log-HAR residuals on fitting rows: the planted input's noise SD (so the planted input carries about
    as much new information as HAR is missing)."""
    ok = rows & np.isfinite(H3).all(axis=1) & np.isfinite(y)
    A1 = np.column_stack([np.ones(ok.sum()), H3[ok]])
    beta, *_ = np.linalg.lstsq(A1, y[ok], rcond=None)
    return float(np.std(y[ok] - A1 @ beta))


def make_targets(v: VolData, horizons=HORIZONS):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {}
        for H in horizons:
            tv = target_variance(v.rv2, H)
            out[H] = np.where(tv > 0, np.log(tv), np.nan).ravel()
        return out


def run(v: VolData, D: VolDesign | None = None, *, smoke=False, seed=12345, initial=INITIAL, step=STEP,
        val_frac=VAL_FRAC, ridge_alphas=RIDGE_ALPHAS, hgb_grid=HGB_GRID, hgb_common=HGB_COMMON, hgb_stages=HGB_STAGES,
        horizons=HORIZONS, targets=None, planted_noise_scale=1.0, shift_k=1, canary_permute=True, n_boot=2000):
    """`targets`, `planted_noise_scale`, `shift_k` and `canary_permute` exist only so tests can make each control fail;
    the pre-registered run uses the defaults."""
    D = build_vol_design(v) if D is None else D
    S, A, N = D.S, D.A, len(D.s)
    rng = np.random.default_rng(seed)
    Y = make_targets(v, horizons) if targets is None else {H: np.asarray(t, float) for H, t in targets.items()}
    inext = np.full((S, A), np.nan)
    inext[:-1] = v.intraday[1:]
    inext, oo = inext.ravel(), v.oo_ret.ravel()
    if smoke:  # nothing real may relate forecasts to anything they are scored against
        Y = {H: permute_finite(y, rng) for H, y in Y.items()}
        inext, oo = permute_finite(inext, rng), permute_finite(oo, rng)
    H3c = har_cube(v.rv2)
    H3 = D.har

    F = {(m, H): np.full(N, np.nan) for m in (*MODELS, *CONTROLS) for H in horizons}
    k_cal, k_tot = np.full(N, np.nan), np.full(N, np.nan)
    selections, test_sessions = [], {}
    for H in horizons:
        y = Y[H]
        base = baseline_forecasts(v, H)
        folds = folds_for(S, H, initial, step, val_frac)
        test_sessions[H] = np.concatenate([f.test for f in folds])
        for fi, f in enumerate(folds):
            tr, va, te = np.isin(D.s, f.train), np.isin(D.s, f.val), np.isin(D.s, f.test)
            fit = tr | va
            for m in ("rw", "ewma"):
                F[(m, H)][te] = base[m][te]
            F[("har", H)] = np.where(te, fit_har(H3, y, D.a, fit, te, True, A), F[("har", H)])
            F[("har_pooled", H)] = np.where(te, fit_har(H3, y, D.a, fit, te, False), F[("har_pooled", H)])
            Fr, sel = fit_ridge_q(D.X, y, D.s, tr, va, te, S, ridge_alphas)
            F[("ridge", H)][te] = Fr[te]; selections.append(["ridge", H, fi, sel])
            Fh, sel = fit_hgb_q(D.X, y, D.s, tr, va, te, S, hgb_grid, hgb_common, hgb_stages)
            F[("hgb", H)][te] = Fh[te]; selections.append(["hgb", H, fi, sel])
            if H == horizons[0]:
                yp = y.copy()
                fr = fit & np.isfinite(y)
                if canary_permute:
                    yp[fr] = rng.permutation(y[fr])
                F[("canary_ridge", H)][te] = fit_ridge_q(D.X, yp, D.s, tr, va, te, S, ridge_alphas)[0][te]
                F[("canary_hgb", H)][te] = fit_hgb_q(D.X, yp, D.s, tr, va, te, S, hgb_grid, hgb_common, hgb_stages)[0][te]
                F[("grand_mean", H)][te] = np.mean(np.exp(y[fr]))  # constant, smeared: exp(mean y) * mean exp(resid)
                planted = y + rng.normal(0, har_residual_sd(H3, y, fr) * planted_noise_scale, N)
                Xp = np.column_stack([D.X, planted])
                F[("planted", H)][te] = fit_ridge_q(Xp, y, D.s, tr, va, te, S, ridge_alphas)[0][te]
                F[("shift", H)] = np.where(te, fit_har(shifted_har(H3c, shift_k), y, D.a, fit, te, True, A),
                                           F[("shift", H)])
                tv_fit = np.exp(y)
                k_cal[te] = scaling_factor(inext ** 2, tv_fit, D.a, fit, A)[D.a[te]]
                k_tot[te] = scaling_factor(oo ** 2, tv_fit, D.a, fit, A)[D.a[te]]
            log(f"H={H} fold {fi + 1}/{len(folds)}")

    out = evaluate(v, D, Y, F, test_sessions, inext, oo, k_cal, k_tot, smoke=smoke, horizons=horizons, n_boot=n_boot)
    out["selections"] = selections
    out["n_test_sessions"] = {str(H): int(len(t)) for H, t in test_sessions.items()}
    return out, F, Y


def evaluate(v, D, Y, F, test_sessions, inext, oo, k_cal, k_tot, *, smoke, horizons=HORIZONS, n_boot=2000):
    S, A = D.S, D.A
    is_etf = np.isin(np.array(v.symbols)[D.a], ETFS)
    event = (D.col("macro_next") > 0) | (D.col("fomc_next") > 0)
    if "earnings_next" in D.names:
        event |= D.col("earnings_next") > 0
    table, pvals, same_rows, ls = [], {}, {}, {}
    for H in horizons:
        tv = np.exp(Y[H])
        rows = np.isin(D.s, test_sessions[H]) & np.isfinite(tv)
        for m in MODELS:
            rows &= np.isfinite(F[(m, H)])
        same_rows[H] = rows
        for m in (*MODELS, *CONTROLS):
            if np.isnan(F[(m, H)]).all():
                continue
            r = rows & np.isfinite(F[(m, H)])
            ls[(m, H)] = session_means(qlike(tv, F[(m, H)]), D.s, r, S)
            ls[(m, H, "mse")] = session_means(sq_err(tv, F[(m, H)]), D.s, r, S)
        for m in (*MODELS, *CONTROLS):
            if (m, H) not in ls:
                continue
            row = {"model": m, "horizon": H, "qlike_mean": float(np.nanmean(ls[(m, H)])),
                   "mse_mean": float(np.nanmean(ls[(m, H, "mse")])), "n_rows": int((rows & np.isfinite(F[(m, H)])).sum())}
            if m != "har":
                row["vs_har"] = paired_bootstrap(ls[(m, H)], ls[("har", H)], n_boot=n_boot)
                row["vs_har_mse"] = paired_bootstrap(ls[(m, H, "mse")], ls[("har", H, "mse")], n_boot=n_boot)
            if m in LEARNED:  # primary: median per-session relative improvement over har
                row["primary_median_vs_har"] = paired_median(ls[(m, H)], ls[("har", H)], n_boot=n_boot)
                pvals[(m, H)] = row["primary_median_vs_har"]["p"]
            table.append(row)
    adj = holm(pvals)
    ref = {(r["model"], r["horizon"]): r for r in table}
    for (m, H), p in adj.items():
        ref[(m, H)]["p_holm"] = p

    H0 = horizons[0]
    can = {c: paired_bootstrap(ls[(c, H0)], ls[("grand_mean", H0)], n_boot=n_boot) for c in ("canary_ridge", "canary_hgb")}
    validity = {
        "positive_har_beats_rw": None if smoke else ref[("rw", H0)]["vs_har"]["diff_lo"] > 0,
        "planted_rel_gt_min": ref[("planted", H0)]["vs_har"]["rel_improvement"] > PLANTED_MIN_REL,
        "canary_ridge_not_better_than_constant": can["canary_ridge"]["diff_hi"] >= 0,
        "canary_hgb_not_better_than_constant": can["canary_hgb"]["diff_hi"] >= 0,
        "shift_rel_gt_min": None if smoke else ref[("shift", H0)]["vs_har"]["rel_improvement"] > SHIFT_MIN_REL,
    }
    validity["run_valid"] = all(x for x in validity.values() if x is not None)

    verdict = []
    for (m, H), p in adj.items():
        pm = ref[(m, H)]["primary_median_vs_har"]
        if p < 0.05 and pm["median_rel"] > 0:
            verdict.append({"model": m, "horizon": H, "result": "learned beats HAR (material)"
                            if pm["median_rel"] >= MATERIAL_REL else "learned beats HAR (detectable, not material)"})
        elif p < 0.05 and pm["median_rel"] < 0:
            verdict.append({"model": m, "horizon": H, "result": "HAR beats learned"})
        else:
            verdict.append({"model": m, "horizon": H, "result": "no significant difference"})

    attribution = []
    for H in horizons:
        attribution.append({"horizon": H, "comparison": "har_pooled vs har (pooling)",
                            **paired_bootstrap(ls[("har_pooled", H)], ls[("har", H)], n_boot=n_boot)})
        attribution.append({"horizon": H, "comparison": "ridge vs har_pooled (extra inputs)",
                            **paired_bootstrap(ls[("ridge", H)], ls[("har_pooled", H)], n_boot=n_boot)})

    segments = []
    for H in horizons:
        tv = np.exp(Y[H])
        rows = same_rows[H]
        thr = np.quantile(F[("rw", H)][rows], 0.9) if rows.any() else np.nan
        segs = {"etf": is_etf, "single_stock": ~is_etf, "event_next": event, "no_event_next": ~event,
                "rw_top_decile": F[("rw", H)] >= thr}
        for name, mask in segs.items():
            r = rows & mask
            if not r.any():
                continue
            base = session_means(qlike(tv, F[("har", H)]), D.s, r, S)
            for m in LEARNED:
                x = session_means(qlike(tv, F[(m, H)]), D.s, r, S)
                pb = paired_bootstrap(x, base, n_boot=n_boot)
                segments.append({"horizon": H, "segment": name, "model": m, "n_rows": int(r.sum()),
                                 "rel_improvement": pb["rel_improvement"], "rel_ci": [pb["rel_lo"], pb["rel_hi"]]})

    calib, risk = [], []
    rows = same_rows[H0]
    month = month_index(v.dates)[D.s]
    daily_target = TARGET_VOL / np.sqrt(252)
    spy = v.symbols.index("SPY")
    for m in MODELS:
        Fm = F[(m, H0)]
        with np.errstate(invalid="ignore", divide="ignore"):
            z = inext / np.sqrt(k_cal * Fm)
            w = daily_target / np.sqrt(k_tot * Fm)
        zr = np.where(rows, z, np.nan)
        calib.append({"model": m, "all": coverage(zr), "etf": coverage(zr[is_etf]), "single_stock": coverage(zr[~is_etf]),
                      "event_next": coverage(zr[event]), "no_event_next": coverage(zr[~event])})
        pr = np.where(rows, w * oo, np.nan)
        per_asset = [risk_targeting_rmse(pr[D.a == j], month[D.a == j], TARGET_VOL) for j in range(A)]
        risk.append({"model": m, "rmse_log_vol_mean_over_assets": float(np.nanmean(per_asset)),
                     "rmse_log_vol_spy": per_asset[spy]})

    return {"table": table, "validity": validity, "verdict": verdict, "attribution": attribution, "segments": segments,
            "calibration": calib, "risk_targeting": risk, "smoke": smoke}


# ----------------------------------------------------------------- power (prerequisite 5)

POWER_PAIRS = {"ewma_vs_rw": None, "ewma094_vs_ewma097": 0.97}


def power(v: VolData, D: VolDesign | None = None, n_boot=2000, mean_block=10, seed=0, horizons=HORIZONS, n_tests=4,
          power_=0.8, alpha=0.05, second_lambda=None):
    """SE of the mean per-session QLIKE difference between two unfitted baselines on the evaluation design (same test
    sessions, rows where both baselines, the HAR inputs and the target are finite), by stationary block bootstrap.
    Converted into a minimum detectable relative improvement against the ewma loss level.

    second_lambda=None: ewma(0.94) - rw (the draft's original proxy; dominated by the random walk's noise).
    second_lambda=0.97: ewma(0.94) - ewma(0.97), two highly correlated forecasts, closer to ridge - har."""
    D = build_vol_design(v) if D is None else D
    Y = make_targets(v, horizons)
    z = norm.ppf(1 - alpha / n_tests / 2) + norm.ppf(power_)
    rng = np.random.default_rng(seed)
    out = []
    for H in horizons:
        tv = np.exp(Y[H])
        base = baseline_forecasts(v, H)
        if second_lambda is not None:
            base["rw"] = ewma(v.rv2, second_lambda).ravel()  # the second forecast of the pair
        tests = np.concatenate([f.test for f in folds_for(D.S, H)])
        rows = np.isin(D.s, tests) & np.isfinite(tv) & np.isfinite(D.har).all(axis=1)
        rows &= np.isfinite(base["rw"]) & np.isfinite(base["ewma"])
        le = session_means(qlike(tv, base["ewma"]), D.s, rows, D.S)
        lr = session_means(qlike(tv, base["rw"]), D.s, rows, D.S)
        ok = np.isfinite(le) & np.isfinite(lr)
        d = (le - lr)[ok]
        boots = np.array([d[stationary_bootstrap_indices(len(d), mean_block, rng)].mean() for _ in range(n_boot)])
        se = float(boots.std(ddof=1))
        se_iid = float(d.std(ddof=1) / np.sqrt(len(d)))
        mde_abs = z * se
        r_s = session_rel_improvement(le, lr)[ok]
        bm = np.array([np.median(r_s[stationary_bootstrap_indices(len(r_s), mean_block, rng)]) for _ in range(n_boot)])
        out.append({"horizon": H, "median_rel": float(np.median(r_s)), "se_median_rel_block": float(bm.std(ddof=1)),
                    "mde_median_rel": float(z * bm.std(ddof=1)), "pair": "ewma094-rw" if second_lambda is None else f"ewma094-ewma{second_lambda:g}",
                    "mean_diff": float(d.mean()), "n_sessions": int(ok.sum()), "n_rows": int(rows.sum()),
                    "se_block": se, "se_iid": se_iid, "z_holm4_80pct": float(z), "mde_abs": mde_abs,
                    "qlike_ewma": float(le[ok].mean()), "mde_rel_vs_ewma": mde_abs / float(le[ok].mean())})
    return out


# ----------------------------------------------------------------- data

def load_dev_vol() -> tuple[VolData, VolDesign]:
    lo, hi = dev_session_range()
    sessions = calendar.sessions(lo, hi)
    panel = build_panel(adjust_splits(io.load_dev()), sessions, list(config.SYMBOLS))
    div = dividend_matrix(panel.dates, panel.symbols, load_dividends())
    split_ex = np.zeros(div.shape, bool)
    di = {d: i for i, d in enumerate(panel.dates)}
    for sp in SPLITS:
        if sp.ex_date in di:
            split_ex[di[sp.ex_date], panel.symbols.index(sp.symbol)] = True
    if max(panel.dates) >= config.HOLDOUT_FIRST_SESSION:
        raise RuntimeError("holdout session in the development panel")
    v = vol_data(panel, build_daily(panel, div, split_ex), load_events(), load_earnings())
    return v, build_vol_design(v)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--power", action="store_true")
    args = ap.parse_args()
    v, D = load_dev_vol()
    log(f"RV² {v.shape}, finite {np.isfinite(v.rv2).mean():.3f}; design {D.X.shape}; earnings "
        f"{'present' if v.earnings_next is not None else 'ABSENT'}")
    if args.power:
        res = {name: power(v, D, second_lambda=lam) for name, lam in POWER_PAIRS.items()}
        path = config.ROOT / "docs/experiments/E03_power.json"
        path.write_text(json.dumps(res, indent=2))
        for name, rs in res.items():
            for r in rs:
                log(r)
        return
    out, F, Y = run(v, D, smoke=args.smoke)
    out["config"] = {"initial": INITIAL, "step": STEP, "val_frac": VAL_FRAC, "ewma_lambda": EWMA_LAMBDA,
                     "earnings_input": v.earnings_next is not None}
    tag = "E03_smoke" if args.smoke else "E03"
    np.savez_compressed(config.ROOT / f"data/processed/{tag}_oos_forecasts.npz", s=D.s, a=D.a,
                        **{f"target_{H}": y for H, y in Y.items()},
                        **{f"F_{m}_{H}": f for (m, H), f in F.items()})
    path = config.ROOT / "docs/experiments" / f"{tag}_results.json"
    path.write_text(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log(f"validity: {out['validity']}")
    if not args.smoke:
        for r in out["table"]:
            vh = r.get("vs_har", {})
            tracking.record_run("E03", {"model": r["model"], "horizon": r["horizon"], **out["config"]}, r,
                                {"trial_id": f"E03-{r['model']}-{r['horizon']}", "horizon": r["horizon"],
                                 "model": r["model"], "metric_primary": "qlike_minus_har",
                                 "value": f"{vh.get('mean_diff', 0.0):.5f}", "ci_low": f"{vh.get('diff_lo', 0.0):.5f}",
                                 "ci_high": f"{vh.get('diff_hi', 0.0):.5f}",
                                 "notes": f"p_holm={r.get('p_holm')}; run_valid={out['validity']['run_valid']}"})
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
