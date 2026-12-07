"""Data-quality validation of the E02 daily bars on development data. Computes NO relationship between features
and labels and fits nothing; it only checks coverage, alignment and the corporate-action handling.

Also computes the pre-specified hindsight list for E02: the three assets with the highest buy-and-hold total
return (prices + dividends) over the development sessions, from prices alone.

  .venv/bin/python scripts/e02_validate_daily_bars.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_e02 import load_dev_daily  # noqa: E402

from aistocks import config  # noqa: E402
from aistocks.daily import daily_features, daily_returns, forward_label, open_to_open_simple  # noqa: E402
from aistocks.dataset import load_events  # noqa: E402
from aistocks.e02 import HORIZONS, build_daily_design  # noqa: E402


def main():
    b = load_dev_daily()
    S, A = b.shape
    out = {"sessions": S, "assets": A, "first_date": str(b.dates[0]), "last_date": str(b.dates[-1])}
    assert b.dates[-1] < config.HOLDOUT_FIRST_SESSION
    out["missing_or_late_open_by_asset"] = {s: int((~np.isfinite(b.open[:, j])).sum()) for j, s in enumerate(b.symbols)
                                           if (~np.isfinite(b.open[:, j])).sum()}
    out["close_stale_gt_5min_by_asset"] = {s: int((b.close_stale_min[:, j] > 5).sum()) for j, s in enumerate(b.symbols)
                                          if (b.close_stale_min[:, j] > 5).sum()}
    out["close_stale_max_min"] = float(np.nanmax(b.close_stale_min))
    f = daily_features(b)
    out["feature_nan_fraction"] = {k: float(np.isnan(v).mean()) for k, v in f.items()}
    out["relvol_masked_by_split_rows"] = int((np.isnan(f["relvol"]) & np.isfinite(
        np.log(b.dollar_volume + 1.0))).sum() - np.isnan(f["relvol"][:21]).sum())

    # splits: adjusted daily returns on split ex-dates are ordinary
    ri, ai = np.nonzero(b.split_ex)
    out["split_ex_date_ret_1d"] = {f"{b.symbols[a]} {b.dates[s]}": float(f["ret_1d"][s, a]) for s, a in zip(ri, ai)}
    out["max_abs_ret_1d"] = float(np.nanmax(np.abs(f["ret_1d"])))
    out["max_abs_ret_1d_where"] = str(np.unravel_index(np.nanargmax(np.abs(f["ret_1d"])), f["ret_1d"].shape))

    # dividends: every ex-date changes the close-to-close return by exactly log((c + D) / c) relative to price-only
    price_only = np.log(b.close / np.vstack([np.full((1, A), np.nan), b.close[:-1]]))
    dr = daily_returns(b)["ret_1d"] - price_only
    exs = b.div > 0
    expect = np.log((b.close + b.div) / b.close)
    ok = exs & np.isfinite(dr)
    out["dividend_ex_dates_in_panel"] = int(exs.sum())
    out["dividend_effect_max_abs_error"] = float(np.nanmax(np.abs(dr[ok] - expect[ok])))
    out["dividend_effect_nonzero_off_ex_dates"] = int((np.abs(dr[~exs & np.isfinite(dr)]) > 1e-12).sum())
    out["dividend_mean_yield_bp"] = float(1e4 * np.nanmean((b.div / np.vstack([np.full((1, A), np.nan), b.close[:-1]]))[exs]))

    # labels: availability, and the last decision with a label stays inside the development window
    D = build_daily_design(b, load_events())
    out["design_rows"] = int(len(D.s)); out["n_features"] = len(D.names); out["feature_names"] = D.names
    for H in HORIZONS:
        lab = forward_label(b, H)
        last = int(np.max(np.nonzero(np.isfinite(lab).any(axis=1))[0]))
        out[f"label_H{H}"] = {"finite_fraction": float(np.isfinite(lab).mean()), "last_decision": str(b.dates[last]),
                              "exit_session_of_last": str(b.dates[last + 1 + H])}
    out["open_to_open_nan_fraction"] = float(np.isnan(open_to_open_simple(b)).mean())

    # pre-specified hindsight list (prices + dividends only)
    tot = np.nansum(daily_returns(b)["ret_1d"], axis=0)
    order = np.argsort(-tot)
    out["buy_and_hold_total_log_return"] = {b.symbols[j]: float(tot[j]) for j in order}
    out["hindsight_top3"] = [b.symbols[j] for j in order[:3]]
    path = config.ROOT / "docs/experiments/E02_daily_bar_validation.json"
    path.write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        if k not in ("feature_names", "buy_and_hold_total_log_return"):
            print(f"{k}: {v}")
    print("top-5 buy-and-hold:", list(out["buy_and_hold_total_log_return"].items())[:5])
    print("wrote", path)


if __name__ == "__main__":
    main()
