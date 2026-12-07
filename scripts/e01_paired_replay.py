"""E01 close-out: recover the pre-registered paired bootstrap ("learned model adds value") by replaying
the frozen E01 code (commit 6a17d56) on development data only.

The original run did not save per-row scores. All E01 models are deterministic (ridge; HGB with
early_stopping=False, no subsampling, random_state=0), so re-running the identical loop reproduces them.
Fidelity gate: every replayed (model, horizon) IC mean / CI / p must equal E01_results.json; otherwise
the paired test is NOT reported. Canaries are skipped (their RNG draws do not feed any other model).

Paired test (pre-registration, "Learned model adds value"): for each horizon, learned model
(ridge, hgb, hgb_clf) vs the better of reversal/momentum at that horizon (higher OOS mean IC); per-session
IC difference over sessions where both are defined; stationary block bootstrap (mean block 10, 2,000
resamples), 95% CI and two-sided centred p (e01.bootstrap_test).

Variants: "as_planned" pairs each model's own per-session ICs (as E01 computed them); "common_rows" (sensitivity,
from the close-out review) scores both on identical rows, since reversal is undefined at 09:45. OOS scores are saved to
data/processed/E01_oos_scores.npz.

  .venv/bin/python scripts/e01_paired_replay.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import run_e01 as R  # frozen constants: HORIZONS, RT_COST, INITIAL, STEP, EMBARGO, VAL_FRAC, MODELS

from aistocks import calendar, config, io
from aistocks.corporate_actions import adjust_splits
from aistocks.dataset import build_design, load_events, triple_barrier
from aistocks.e01 import bootstrap_test, cs_demean, fit_hgb, fit_ridge, holm, ic_by_session
from aistocks.features import compute_features
from aistocks.panel import build_panel
from aistocks.walkforward import expanding_folds

LEARNED = ("ridge", "hgb", "hgb_clf")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    sessions = calendar.sessions(dt.date(2023, 4, 3), config.HOLDOUT_FIRST_SESSION - dt.timedelta(days=1))
    panel = build_panel(adjust_splits(io.load_dev()), sessions, list(config.SYMBOLS))
    D = build_design(panel, R.HORIZONS, load_events())
    A = len(D.symbols)
    rv60 = compute_features(panel)["rv_60m"]
    spy = D.symbols.index("SPY")
    cls = {h: triple_barrier(panel, h, rv60, R.RT_COST, ref_asset=spy)[D.s, D.k, D.a] for h in R.HORIZONS}
    del rv60, panel
    log(f"design X={D.X.shape}")

    folds = expanding_folds(len(sessions), R.INITIAL, R.STEP, R.EMBARGO, R.VAL_FRAC)
    i_rev, i_mom = D.names.index("ret_15m"), D.names.index("ret_since_open")
    scores = {(m, h): np.full(len(D.s), np.nan) for m in R.MODELS for h in R.HORIZONS}
    for h in R.HORIZONS:
        y_rel = cs_demean(D.labels[h], D.t)
        for fi, f in enumerate(folds):
            tr, va, te = (np.isin(D.s, f.train), np.isin(D.s, f.val), np.isin(D.s, f.test))
            trl, val_ = tr & np.isfinite(y_rel), va & np.isfinite(y_rel)
            ctx = (D.t[val_], D.a[val_])
            scores[("reversal", h)][te] = -D.X[te, i_rev]
            scores[("momentum", h)][te] = D.X[te, i_mom]
            pred, _ = fit_ridge(D.X[trl], y_rel[trl], D.X[val_], y_rel[val_], ctx, A)
            scores[("ridge", h)][te] = pred(D.X[te])
            pred, _ = fit_hgb(D.X[trl], y_rel[trl], D.X[val_], y_rel[val_], ctx, A, classifier=False)
            scores[("hgb", h)][te] = pred(D.X[te])
            trc, vac = trl & np.isfinite(cls[h]), val_ & np.isfinite(cls[h])
            pred, _ = fit_hgb(D.X[trc], cls[h][trc], D.X[vac], y_rel[vac], (D.t[vac], D.a[vac]), A,
                              classifier=True, yva_cls=cls[h][vac])
            scores[("hgb_clf", h)][te] = pred(D.X[te])
            log(f"h={h} fold {fi + 1}/{len(folds)}")

    test_sessions = np.concatenate([f.test for f in folds])
    frozen = {(r["model"], r["horizon"]): r for r in
              json.loads((config.ROOT / "docs/experiments/E01_results.json").read_text())["results"]}

    # ---- fidelity gate
    per_sess, fidelity = {}, []
    for (m, h), sc in scores.items():
        oos = np.isin(D.s, test_sessions) & np.isfinite(sc) & np.isfinite(D.labels[h])
        us, ic_s = ic_by_session(sc[oos], D.labels[h][oos], D.t[oos], D.a[oos], D.s[oos], A)
        per_sess[(m, h)] = dict(zip(us.tolist(), ic_s.tolist()))
        mean, lo, hi, p = bootstrap_test(ic_s)
        ref = frozen[(m, str(h))]
        diff = max(abs(mean - ref["ic_mean"]), abs(lo - ref["ic_lo"]), abs(hi - ref["ic_hi"]), abs(p - ref["p"]))
        fidelity.append({"model": m, "horizon": str(h), "replay_ic": mean, "frozen_ic": ref["ic_mean"], "max_abs_diff": diff})
        log(f"fidelity {m:>8} h={h!s:>5} replay={mean:+.6f} frozen={ref['ic_mean']:+.6f} diff={diff:.2e}")
    reproduced = all(f["max_abs_diff"] < 1e-9 for f in fidelity)

    out = {"reproduced_exactly": reproduced, "fidelity": fidelity, "paired": []}
    # save OOS scores so no future analysis needs a replay (gitignored location)
    oos_rows = np.isin(D.s, test_sessions)
    np.savez_compressed(config.ROOT / "data/processed/E01_oos_scores.npz", s=D.s[oos_rows], k=D.k[oos_rows],
                        a=D.a[oos_rows], t=D.t[oos_rows],
                        **{f"label_{h}": D.labels[h][oos_rows] for h in R.HORIZONS},
                        **{f"score_{m}_{h}": sc[oos_rows] for (m, h), sc in scores.items()})

    if reproduced:
        for variant in ("as_planned", "common_rows"):
            pvals, rows = {}, []
            for h in R.HORIZONS:
                base = max(("reversal", "momentum"), key=lambda b: frozen[(b, str(h))]["ic_mean"])
                for m in LEARNED:
                    if variant == "as_planned":  # each model's own E01 per-session ICs, paired by session
                        ps_m, ps_b = per_sess[(m, h)], per_sess[(base, h)]
                    else:  # sensitivity: both scored on exactly the same rows (drops 09:45, where reversal is undefined)
                        ok = (np.isin(D.s, test_sessions) & np.isfinite(scores[(m, h)]) & np.isfinite(scores[(base, h)])
                              & np.isfinite(D.labels[h]))
                        ps_m = dict(zip(*[v.tolist() for v in ic_by_session(scores[(m, h)][ok], D.labels[h][ok], D.t[ok], D.a[ok], D.s[ok], A)]))
                        ps_b = dict(zip(*[v.tolist() for v in ic_by_session(scores[(base, h)][ok], D.labels[h][ok], D.t[ok], D.a[ok], D.s[ok], A)]))
                    common = sorted(set(ps_m) & set(ps_b))
                    d = np.array([ps_m[s] - ps_b[s] for s in common])
                    d = d[np.isfinite(d)]
                    mean, lo, hi, p = bootstrap_test(d)
                    rows.append({"variant": variant, "horizon": str(h), "learned": m, "baseline": base, "mean_diff": mean,
                                 "ci_lo": lo, "ci_hi": hi, "p": p, "n_sessions": int(len(d)),
                                 "learned_better_ci_excludes_0": bool(lo > 0), "baseline_better_ci_excludes_0": bool(hi < 0)})
                    pvals[(m, str(h))] = p
                    log(f"{variant} h={h!s:>5} {m:>8} - {base}: {mean:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.4f}")
            adj = holm(pvals)
            for row in rows:
                row["p_holm_15"] = adj[(row["learned"], row["horizon"])]
            out["paired"] += rows
    else:
        log("NOT reproduced exactly -> paired test not reported")
    path = config.ROOT / "docs/experiments/E01_paired_replay.json"
    path.write_text(json.dumps(out, indent=2))
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
