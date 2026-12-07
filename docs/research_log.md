# Research log

## 2026-12-05 — Project start
- Verified the Databento file (SHA-256 matches manifest). 11,502,572 rows, 10,408,704 regular-session rows, 30 symbols, 909 sessions (2023-04-03 .. 2026-11-13).
- Holdout physically split: 2026-07-10 .. 2026-11-13 (90 sessions). Only counts/calendar facts were inspected.
- Bug found and fixed in my own verification script: polars `dt.hour()` returns Int8, so `hour*60` overflowed and no regular-session minutes were detected on the first run. Cast to Int32. (Exactly the kind of bug the planned oracle tests must catch.)
- Found: prices are NOT split-adjusted (NVDA 2024-06-10 10:1, WMT 2024-02-26 3:1, XLB/XLE/XLK/XLU/XLY 2025-12-05 2:1).
- Found: coverage gaps DIA 85.8%, XLRE 90.2%, EEM 91.2%, COST 94.2% of regular-session minutes. EQUS.MINI volume is partial-venue.
- Open issue: 2025-07-03 (early close) has a bar after 13:00; 2024-10-21 missing one SPY minute.
- E00 (descriptive, dev only): break-even directional accuracy at 2 bp round trip is 77% at 1 min, 53.4% at 60 min, 51.2% open→close. Horizons < 15 min deprioritised.

## 2026-12-05 — Citation verification (independent agent)
- 14 references checked; all exist. Corrections applied to docs/01: GKX R² is not confined to small stocks (my claim was wrong;
  replaced with Avramov-Cheng-Metzker 2023 on trading profits); LLM look-ahead wording softened (Glasserman & Lin find in-sample
  "distraction" dominates; Lopez-Lira & Tang test post-cutoff); McLean-Pontiff 26%/58% split; Chordia et al. 5-60 min, 1996-2002 sample;
  Chague et al. 2020 working paper; Zeng et al. + PatchTST counterpoint; M6 journal citation. 17 references remain unverified (listed in docs/01).
- User feedback: single-model architecture is not a requirement. Added buy/hold/sell (triple-barrier) classifier arm to E01.

## 2026-12-07 — E01 run (pre-registration frozen at 6a17d56)
- Full run on 819 dev sessions, 5 folds, 569 OOS sessions. Holdout untouched.
- **Canaries pass:** canary_ridge IC −0.0007 [−0.0077, +0.0063], canary_hgb +0.0013 [−0.0035, +0.0060]. Run is valid.
- **H1 holds.** Holm p < 0.05 for: reversal at all 5 horizons (IC 0.0105–0.0156; 15m +0.0143, 30m +0.0154, 60m +0.0156,
  120m +0.0107, close +0.0105) and hgb_clf at 15m (+0.0089). Holm p = 0.0125 is the floor (25 × 1/2000 bootstrap resolution).
  As expected in the prior, |IC| < 0.03.
- **Not economically interesting.** Break-even one-way cost for every model/horizon is ≤ 0.52 bp (criterion: ≥ 2 bp).
  Net Sharpe at 1 bp one-way is negative everywhere (e.g. reversal 15m −14.0, 60m −3.05, 120m −1.17).
- **Learned models do not add value:** every learned model's IC is below reversal's at the same horizon
  (best: hgb_clf 15m 0.0089 vs reversal 0.0143). The formal paired test was not run (scores are not saved); with the
  learned models' point estimates all below reversal, it cannot show them ahead.
- Momentum is weakly negative at all horizons (consistent with reversal); not significant after Holm.
- Interpretation: a real but tiny intraday cross-sectional reversal in this 30-asset universe, far too small for a
  tercile portfolio to pay proportional costs. The pre-registration's pivot rule covers "H1 fails"; here H1 passes but the
  economic criterion fails, which leads to the same decision for the directional tracks: deprioritise them.

## 2026-12-07 — E01 post-hoc robustness of the reversal IC (diagnostic, not a pre-registered test)
- The independent quant-reviewer pass was started and stopped before finishing; no review yet. This check was done instead.
- `scripts/e01_reversal_robustness.py` → `E01_reversal_robustness.json`. Same 569 OOS sessions; `base` reproduces E01 exactly.
- IC at 15m / 60m / close:
  - base −ret_15m: +0.0143 / +0.0156 / +0.0105
  - window ending 1 min earlier (skip1): +0.0125 / +0.0160 / +0.0106 → not bid-ask bounce on the shared close
    (the label already enters at the next bar's open).
  - skip5: +0.0056 / +0.0102 / +0.0081 → much of the effect sits in the most recent few minutes, the usual short-term reversal pattern.
  - fresh-bar rows only: +0.0145 / +0.0158 / +0.0109; without DIA/XLRE/EEM/COST: +0.0148 / +0.0155 / +0.0112 → not stale prices.
  - ETFs only: +0.0173 / +0.0181 / +0.0087; stocks only: +0.0122 / +0.0135 / +0.0112 → present in both halves.
- Conclusion unchanged: the reversal signal looks real, not mechanical, and it is still far too small to cover costs
  (break-even ≤ 0.52 bp one-way). Intraday cross-sectional direction is deprioritised per the pre-registration.

## 2026-12-06 — E01 close-out: independent review and recovered paired test
- **Independent review** (quant-reviewer, read-only) found no blocking bug. Protocol adherence, development-only split and
  cost/turnover accounting are OK. The conclusions needed rewording, now applied in `E01_results.md` §1–4 and summarised in §6:
  - canaries only rule out evaluation-path leaks; feature causality rests on the property tests;
  - the IC averages ~25 decisions per session, while the portfolio trades a subset, and reversal is undefined at 09:45;
  - the reversal tercile's gross P&L CI excludes 0 only at 120m, and break-evens are 4–100× below the 2 bp bar;
  - ridge chose α = 1e4, the top of the grid, in 19 of 25 selections;
  - the five reversal tests are one finding.
- **Paired bootstrap recovered.** The earlier entry said it was not run. `scripts/e01_paired_replay.py` replayed the frozen,
  deterministic code on development data only; all 25 ICs/CIs/p-values matched exactly (difference 0.0), so this is the planned test.
  - Learned − reversal: 0 of 15 positive; reversal significantly better in 10 of 15 (9 of 15 on same rows; 3 survive Holm over 15).
  - "Learned model adds value": **not met**, now by the planned test rather than by observation.
  - Scores saved to `data/processed/E01_oos_scores.npz`.
- **E01 closed.** Holdout untouched throughout.
- **Next:** `E02_preregistration_DRAFT.md`, a daily cross-sectional experiment. It is a draft, awaiting review and prerequisites (dividend adjustment).

## 2026-12-07 — Corporate actions: free-source dividends, split confirmation, feed validation (E02 prerequisite)
- **Sources (free, public), fetched 2026-12-07 UTC:**
  - Yahoo Finance chart API (`events=div|split`): all 30 symbols.
  - Nasdaq dividend-history API: Nasdaq-listed symbols only (QQQ, AAPL, MSFT, GOOG, META, NVDA, WMT, COST). It returns
    "not available for Non-Nasdaq symbols" for the other 20, and a valid no-history response for AMZN and TSLA.
  - Tools: `scripts/corporate_actions/` (fetch.sh run with bash, validate.py, trim.py, build_dividend_table.py).
    Per-ticker statuses: `docs/experiments/corporate_actions_fetch_status.txt`.
- **Holdout incident, contained:** the first Yahoo request used an end time of 2026-07-14, so it returned 2 daily bars per
  ticker (60 total) dated 2026-07-10 and 07-13, inside the holdout period. Only their timestamps were read (to detect this),
  never prices, and the files were deleted. The refetch caps period2 at 2026-07-10 00:00 New York. validate.py rejects any
  response containing a bar at or after the cutoff (none did; every last bar is 2026-07-09) and saves only events, never bars.
  Nasdaq rows with ex-dates on or after 2026-07-10 (17) were dropped before any analysis. The locked holdout file was not accessed.
- **Splits:** Yahoo lists exactly the 7 splits in `SPLITS` and no others. This confirms the five Dec-2025 sector-ETF splits
  previously inferred only from the data.
- **Dividends:** `data/events/dividends.csv` has 380 dev-window ex-dates for 28 payers (AMZN and TSLA pay none per both sources).
  - Two-source agreement (8 symbols, 99 ex-dates): all dates match; amounts agree within Yahoo's 3-decimal rounding (≤ 0.0005/share).
    Nasdaq's exact amounts are used; Yahoo amounts are already split-adjusted (confirmed via NVDA 10:1 and WMT 3:1).
  - Single-source (Yahoo) for 20 symbols, 281 ex-dates: 14 ETFs plus JPM, BAC, UNH, JNJ, XOM, CVX.
  - Cadence: no unexplained gaps. GOOG and META first ex-dates are 2024-06-10 and 2024-02-21 (dividend initiations).
    DIA is monthly, EEM semi-annual; the COST $15 special (2023-12-27) is included.
- **Feed check** (`validate_dividends_against_feed.py` → `dividend_feed_validation.json`, dev data only):
  - Relative overnight return into ex-dates regressed on −yield: slope +1.15 ± 0.10 (n = 380). Placebos at ex−1 / ex+1:
    +0.01 ± 0.12 / −0.01 ± 0.09.
  - Single-source subsets: ETFs +1.11 ± 0.11, stocks +1.24 ± 0.35.
  - Conclusion: the feed is **not** dividend-adjusted and the dates are right. Adding cash counts the dividend once.
  - No symbol deviates from the expected drop by ≥ 2 SE. Coverage: every ex-date has a fresh previous close and a first print ≤ 5 min after the open.
- **Rule implemented** (`src/aistocks/dividends.py`): entitled iff entry_session < ex_session ≤ exit_session. Cash is added to
  the exit value; shorts pay it automatically.
- **Tests** (`tests/test_dividends.py`, 20): carried-in vs opened-at-ex-open, for longs and shorts; flat overnight; intraday;
  two ex-dates; a property test that chained positions partition dividends exactly once; guards for holdout dates,
  duplicates and non-session ex-dates; table integrity. Two off-by-one mutations of the rule each fail 5 tests. Suite: 82 passed.
- **Remaining gaps:**
  - 20 symbols have one dividend source; the price-feed check is the independent evidence for them.
  - Special or irregular distributions missing from Yahoo would not be caught by the cadence check.
  - The `gap`/`prev_session_ret` features remain raw on ex-dates.
  - The E02 label builder (not written yet) must use `entitled_cash`.
