"""Run E04 (see docs/experiments/E04_preregistration.md once frozen; DRAFT until then).

  .venv/bin/python scripts/run_e04.py --smoke   # targets permuted (reveals nothing)
  .venv/bin/python scripts/run_e04.py           # the pre-registered run (only after the pre-registration is frozen)

Reuses E03's out-of-sample forecasts (data/processed/E03_oos_forecasts.npz, frozen code e191b83) unchanged; fits only
the HAR-with-events models on E03's folds. Development sessions only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_e03  # noqa: E402
from aistocks import config, tracking  # noqa: E402
from aistocks.e03 import (ETFS, VolData, VolDesign, coverage, month_index, paired_bootstrap, paired_median,  # noqa: E402
                          permute_finite, qlike, risk_targeting_rmse, scaling_factor, session_means)
from aistocks.e04 import event_inputs, fit_harx, fit_harx_asset  # noqa: E402

E03_NPZ = config.ROOT / "data/processed/E03_oos_forecasts.npz"
E03_JSON = config.ROOT / "docs/experiments/E03_results.json"
MATERIAL_REL = 0.03
SHIFT_MAX_KEEP = 0.5
HORIZONS = (1, 5)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def e03_reference(e03_json=E03_JSON) -> float:
    o = json.loads(Path(e03_json).read_text())
    return next(r["primary_median_vs_har"]["median_rel"] for r in o["table"] if r["model"] == "ridge" and r["horizon"] == 1)


def run(v: VolData, D: VolDesign, e03: dict, e03_ref: float, *, smoke=False, seed=12345, initial=run_e03.INITIAL,
        step=run_e03.STEP, val_frac=run_e03.VAL_FRAC, horizons=HORIZONS, n_boot=2000, earnings_shift=1,
        earnings_shift_early=-1):
    """e03: arrays from E03_oos_forecasts.npz (keys target_H, F_<model>_H). `earnings_shift` and `earnings_shift_early`
    exist only so tests can make the shift controls fail (0 = no shift); the pre-registered run uses the defaults."""
    S, A, N = D.S, D.A, len(D.s)
    rng = np.random.default_rng(seed)
    Y = {H: np.asarray(e03[f"target_{H}"], float) for H in horizons}

    # control 3 (reuse integrity) on the real targets, before anything is permuted
    rows03 = {}
    for H in horizons:
        r = np.isfinite(Y[H])
        for m in run_e03.MODELS:
            r &= np.isfinite(e03[f"F_{m}_{H}"])
        rows03[H] = r
    tv1 = np.exp(Y[1])
    reproduced = paired_median(session_means(qlike(tv1, e03["F_ridge_1"]), D.s, rows03[1], S),
                               session_means(qlike(tv1, e03["F_har_1"]), D.s, rows03[1], S), n_boot=n_boot)["median_rel"]

    inext = np.full((S, A), np.nan)
    inext[:-1] = v.intraday[1:]
    inext, oo = inext.ravel(), v.oo_ret.ravel()
    if smoke:
        Y = {H: permute_finite(y, rng) for H, y in Y.items()}
        inext, oo = permute_finite(inext, rng), permute_finite(oo, rng)

    H3 = D.har
    F = {(m, H): np.full(N, np.nan) for m in ("harx", "harx_asset", "harx_shift", "harx_shift_early") for H in horizons}
    coefs, k_cal, k_tot = [], np.full(N, np.nan), np.full(N, np.nan)
    for H in horizons:
        y = Y[H]
        E = event_inputs(v, H)
        for fi, f in enumerate(run_e03.folds_for(S, H, initial, step, val_frac)):
            fit, te = np.isin(D.s, np.concatenate([f.train, f.val])), np.isin(D.s, f.test)
            Fx, c = fit_harx(H3, E, y, fit, te)
            F[("harx", H)][te] = Fx[te]
            coefs.append({"horizon": H, "fold": fi, **c})
            F[("harx_asset", H)][te] = fit_harx_asset(H3, E, y, D.a, fit, te, A)[0][te]
            if H == 1:
                Es = event_inputs(v, 1, earnings_shift=earnings_shift)
                F[("harx_shift", H)][te] = fit_harx(H3, Es, y, fit, te)[0][te]
                Ee = event_inputs(v, 1, earnings_shift=earnings_shift_early)
                F[("harx_shift_early", H)][te] = fit_harx(H3, Ee, y, fit, te)[0][te]
                tvf = np.exp(y)
                k_cal[te] = scaling_factor(inext ** 2, tvf, D.a, fit, A)[D.a[te]]
                k_tot[te] = scaling_factor(oo ** 2, tvf, D.a, fit, A)[D.a[te]]
        log(f"H={H} fitted")

    earn = event_inputs(v, 1)[:, 0] > 0
    is_etf = np.isin(np.array(v.symbols)[D.a], ETFS)

    def loss(m, H, rows):
        Fm = e03[f"F_{m}_{H}"] if m in run_e03.MODELS else F[(m, H)]
        return session_means(qlike(np.exp(Y[H]), Fm), D.s, rows, S)

    rows = {H: rows03[H] & np.isfinite(F[("harx", H)]) for H in horizons}
    out = {"n_rows": {str(H): int(rows[H].sum()) for H in horizons},
           "n_rows_e03": {str(H): int(rows03[H].sum()) for H in horizons}}

    pm = paired_median(loss("ridge", 1, rows[1]), loss("harx", 1, rows[1]), n_boot=n_boot)
    out["primary"] = pm
    if pm["p"] < 0.05 and pm["median_rel"] >= MATERIAL_REL:
        out["verdict"] = "ridge beats harx (material)"
    elif pm["p"] < 0.05 and pm["median_rel"] > 0:
        out["verdict"] = "ridge beats harx (detectable, not material)"
    elif pm["p"] < 0.05:
        out["verdict"] = "harx beats ridge"
    else:
        out["verdict"] = "no significant difference"

    er = rows[1] & earn
    pos = paired_bootstrap(loss("harx", 1, er), loss("har", 1, er), n_boot=n_boot)
    shf = paired_bootstrap(loss("harx_shift", 1, er), loss("har", 1, er), n_boot=n_boot)
    she = paired_bootstrap(loss("harx_shift_early", 1, er), loss("har", 1, er), n_boot=n_boot)
    out["controls"] = {"positive_earnings_rows": pos, "shift_earnings_rows": shf, "shift_early_earnings_rows": she, "reuse_reproduced": reproduced,
                       "reuse_reference": e03_ref}
    out["validity"] = {
        "positive_harx_beats_har_on_earnings": None if smoke else pos["diff_hi"] < 0,
        "shift_loses_half_the_gain": None if smoke else shf["rel_improvement"] <= SHIFT_MAX_KEEP * pos["rel_improvement"],
        "shift_early_loses_half_the_gain":
            None if smoke else she["rel_improvement"] <= SHIFT_MAX_KEEP * pos["rel_improvement"],
        "reuse_integrity": round(reproduced, 3) == round(e03_ref, 3),
    }
    out["validity"]["run_valid"] = all(x for x in out["validity"].values() if x is not None)

    sec = []
    for H in horizons:
        segs = {"all": rows[H], "no_earnings": rows[H] & ~earn, "earnings": rows[H] & earn,
                "etf": rows[H] & is_etf, "single_stock": rows[H] & ~is_etf}
        for seg, r in segs.items():
            if not r.any():
                continue
            for a, b in (("ridge", "harx"), ("harx", "har"), ("harx_asset", "harx")):
                x, z = loss(a, H, r), loss(b, H, r)
                sec.append({"horizon": H, "segment": seg, "comparison": f"{a} vs {b}",
                            "median": paired_median(x, z, n_boot=n_boot), "mean": paired_bootstrap(x, z, n_boot=n_boot)})
    out["secondary"] = sec

    month, spy = month_index(v.dates)[D.s], v.symbols.index("SPY")
    with np.errstate(invalid="ignore", divide="ignore"):
        z = inext / np.sqrt(k_cal * F[("harx", 1)])
        w = (run_e03.TARGET_VOL / np.sqrt(252)) / np.sqrt(k_tot * F[("harx", 1)])
    zr = np.where(rows[1], z, np.nan)
    pr = np.where(rows[1], w * oo, np.nan)
    per_asset = [risk_targeting_rmse(pr[D.a == j], month[D.a == j], run_e03.TARGET_VOL) for j in range(A)]
    out["harx_calibration"] = {"all": coverage(zr), "earnings": coverage(zr[earn]), "no_earnings": coverage(zr[~earn])}
    out["harx_risk_targeting"] = {"mean_over_assets": float(np.nanmean(per_asset)), "spy": per_asset[spy]}
    out["coefficients"] = coefs
    out["smoke"] = smoke
    return out, F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    v, D = run_e03.load_dev_vol()
    if v.earnings_next is None:
        raise RuntimeError("data/events/earnings.csv is required")
    e03 = dict(np.load(E03_NPZ))
    if not (np.array_equal(e03["s"], D.s) and np.array_equal(e03["a"], D.a)):
        raise RuntimeError("E03 forecasts do not match the current design rows")
    out, F = run(v, D, e03, e03_reference(), smoke=args.smoke)
    tag = "E04_smoke" if args.smoke else "E04"
    np.savez_compressed(config.ROOT / f"data/processed/{tag}_oos_forecasts.npz", s=D.s, a=D.a,
                        **{f"F_{m}_{H}": f for (m, H), f in F.items()})
    path = config.ROOT / "docs/experiments" / f"{tag}_results.json"
    path.write_text(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log(f"validity: {out['validity']}")
    log(f"primary ridge vs harx (H=1): {out['primary']} -> {out['verdict']}")
    if not args.smoke:
        p = out["primary"]
        tracking.record_run("E04", {"model": "ridge_vs_harx", "horizon": 1}, out["primary"],
                            {"trial_id": "E04-ridge_vs_harx-1", "horizon": 1, "model": "ridge_vs_harx",
                             "metric_primary": "median_session_rel_qlike", "value": f"{p['median_rel']:.5f}",
                             "ci_low": f"{p['median_lo']:.5f}", "ci_high": f"{p['median_hi']:.5f}",
                             "notes": f"p={p['p']}; run_valid={out['validity']['run_valid']}"})
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
