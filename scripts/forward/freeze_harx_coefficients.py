"""F01/H01 input: HAR-X (and per-asset HAR) coefficients fitted once on ALL development data, plus a check that the same
code reproduces E04's fold-by-fold harx forecasts exactly. Development data only.

  PYTHONPATH=src .venv/bin/python scripts/forward/freeze_harx_coefficients.py

Writes docs/experiments/F01_harx_coefficients.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_e03  # noqa: E402
from aistocks import config  # noqa: E402
from aistocks.e03 import _ols  # noqa: E402
from aistocks.e04 import EVENTS, event_inputs, fit_harx  # noqa: E402

OUT = ROOT / "docs/experiments/F01_harx_coefficients.json"


def main():
    v, D = run_e03.load_dev_vol()
    Y = run_e03.make_targets(v)
    e04 = np.load(config.ROOT / "data/processed/E04_oos_forecasts.npz")
    out = {"data": "development sessions only", "first_session": str(v.dates[0]), "last_session": str(v.dates[-1])}
    for H in (1, 5):
        y, E = Y[H], event_inputs(v, H)
        allrows = np.ones(len(y), bool)
        _, coef = fit_harx(D.har, E, y, allrows, allrows)
        # per-asset HAR on all dev data (reference model for H01)
        ok = np.isfinite(D.har).all(axis=1) & np.isfinite(y)
        har = {}
        for j, sym in enumerate(v.symbols):
            r = ok & (D.a == j)
            beta, sm = _ols(D.har[r], y[r])
            har[sym] = {"intercept": float(beta[0]), "har": [float(b) for b in beta[1:]], "smear": sm, "n": int(r.sum())}
        # reproduction of E04's walk-forward harx forecasts with the same code
        rep = np.full(len(y), np.nan)
        for f in run_e03.folds_for(D.S, H):
            fit, te = np.isin(D.s, np.concatenate([f.train, f.val])), np.isin(D.s, f.test)
            rep[te] = fit_harx(D.har, E, y, fit, te)[0][te]
        ref = e04[f"F_harx_{H}"]
        both = np.isfinite(ref) | np.isfinite(rep)
        same = bool(np.array_equal(np.isfinite(ref), np.isfinite(rep)) and np.allclose(ref[both], rep[both], rtol=1e-12))
        # the recorded numbers alone must reproduce fit_harx's all-dev forecasts
        F_fit = fit_harx(D.har, E, y, allrows, allrows)[0]
        lin = coef["intercept"] + sum(coef[f"har{i}"] * D.har[:, i] for i in range(3)) \
            + sum(coef[k] * E[:, j] for j, k in enumerate(EVENTS))
        F_json = np.exp(lin) * coef["smear"]
        ok_f = np.isfinite(F_fit)
        json_ok = bool(np.array_equal(ok_f, np.isfinite(F_json)) and np.allclose(F_fit[ok_f], F_json[ok_f], rtol=1e-10))
        okr = ok_f & np.isfinite(y)
        resid_sd = float(np.std(y[okr] - lin[okr], ddof=len(coef) - 1))  # log-scale residual SD (coverage bands)
        out[f"H{H}"] = {"json_numbers_reproduce_fit": json_ok, "harx_resid_sd_log": resid_sd, "harx": coef, "harx_event_order": list(EVENTS), "har_per_asset": har,
                        "n_fit_rows": int((ok & np.isfinite(E).all(axis=1)).sum()),
                        "reproduces_e04_fold_forecasts": same}
        print(f"H={H}: harx {({k: round(val, 3) for k, val in coef.items()})}; reproduces E04: {same}; JSON reproduces fit: {json_ok}")
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
