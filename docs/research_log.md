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

## 2026-12-07 — E02 prerequisites (no E02 run; draft updated for review)
- **Splits in the feed** (`scripts/corporate_actions/validate_splits_in_feed.py` → `split_feed_validation.json`):
  - The raw feed is unadjusted; gaps at the ex-date open equal −log(ratio) within 0.011.
  - Extended-hours bars switch basis at the ex-date as `adjust_splits` assumes. No mixed basis, and no unlisted split-like jumps.
  - **Volume across splits is unreliable:** raw 20-session median share volume after the five 2:1 ETF splits is 0.73–1.22× the
    pre-split level, vs ~1.4× expected (2× split × ~0.7 December seasonal, from XLF/XLV). WMT 2.0× for 3:1, NVDA 7.7× for 10:1.
  - E02 masks relative volume within 20 sessions after a split. E01's 5-session relvol baseline was affected for 7 × 5 rows (negligible; noted).
- **Daily bars, features, labels** (`src/aistocks/daily.py`, `src/aistocks/e02.py`, `scripts/run_e02.py`):
  - Dividend-aware overnight and close-to-close returns; entitlement-aware labels; staggered tranches; positive and shift controls.
  - Per-row OOS scores saved.
  - `fit_ridge`/`fit_hgb` take optional grids whose defaults are E01's; fold-1 h = 60 scores are identical to the frozen replay.
- **Data-quality validation** (`scripts/e02_validate_daily_bars.py`): 819 × 30, no late opens, no stale closes. Every
  dividend changes ret_1d exactly as intended. Labels end inside dev. Hindsight list NVDA, GOOG, META (price-only buy-and-hold).
- **Tests:** 102 pass. Four dividend mutations and one embargo mutation are caught.
  - A synthetic test caught my own generator error: a reversal planted overnight is already used up at a next-open entry.
    The negative IC was correct behaviour; the generator was fixed.
- **Grids fixed in the draft before any E02 output:** ridge α ∈ {0.1 … 1e6}; hgb with 15 leaves, min leaf {100, 400}, iterations {25, 50, 100, 200}.
- No E02 smoke or real run yet; the pre-registration is not frozen.

## 2026-12-07 — E02 smoke run: validity check failed; real-return economics exposed (pre-registration NOT frozen)
- `run_e02.py --smoke` on dev data only (labels globally permuted). Canaries pass (ridge +0.0054 [−0.0075, +0.0181],
  hgb +0.0015 [−0.0127, +0.0148]); positive control +0.571; all 8 primary tests Holm p ≥ 0.90.
- **Shift control failed** (|−0.018 − 0.003| = 0.021 < 0.05). This was certain by construction: under permuted labels no
  information, future or not, relates to the label. It is a smoke-mode design error, not a leak. Paused before freezing.
- **Exposure (my error):** smoke mode permuted only the labels. The portfolio economics use real open-to-open returns from the
  bars, so the label-free rules' smoke economics are their real OOS economics. Seen before noticing — break-even one-way:
  reversal_1d −0.07 bp (H = 1) and 1.16 bp (H = 5); reversal_5d 1.39 bp (H = 1) and 11.50 bp (H = 5). Sharpe and net-return
  fields in `E02_smoke_results.json` were not inspected. The IC results were not exposed (permuted labels).
  The success criteria were fixed in the draft beforehand.
- **Noise floor:** ridge and hgb trained on permuted labels show 11–13 bp break-even at H = 5 on real returns, so a ≥ 5 bp
  break-even alone is weak evidence at H = 5.
- **End-of-sample positions:** 20–54 held positions per strategy have no exit price at the end of the sample; their returns are set to 0 but costs are charged.
- Proposed fixes awaiting approval: permute returns in smoke mode; shift control N/A in smoke; economics end at the last
  closable session; record the exposure in the pre-registration.

## 2026-12-07 — E02 smoke rerun after approved fixes: canaries failed (pre-registration NOT frozen)
- Fixes applied (approved): smoke mode permutes portfolio returns as well as labels (`permuted_returns`); the shift control
  is N/A in smoke mode; economics stop at the last closable session (`closable_sessions`). Missing period returns are now 0
  everywhere. Tests: 105 pass; reverting the return permutation is caught by `test_smoke_permutes_portfolio_returns...`.
- Smoke rerun (dev only): positive control +0.575 (pass). **Both shuffled-label canaries failed:** ridge −0.0165
  [−0.0307, −0.0023], hgb −0.0174 [−0.0315, −0.0034]. All 8 primary tests have Holm p ≥ 0.90. The values changed from the first
  smoke run (+0.0054, +0.0015) only because the return permutation now consumes RNG draws first.
- Diagnostics (`scripts/diagnostics/`; permuted labels only, nothing real revealed):
  - Fixed smoke canary scores vs 500 fresh label permutations: two-sided p 0.036 (ridge), 0.020 (hgb). The shift-control score
    (−0.0177) gives 0.030.
  - Across permutations these three ICs are nearly uncorrelated (r ≤ 0.19), so all three being ≈ −2.2 SD together is
    improbable as a pure coincidence.
  - The smoke label vector (seed 12345) is unbiased: 300 pure-noise scores give mean IC −0.0005 (SD 0.0078).
  - Not resolved. Not re-seeded (that would game the check).
- **Design point:** with two canaries each tested at 95%, a valid run is declared invalid by chance roughly 5–10% of the time.

## 2026-12-07 — E02 multi-seed smoke: validity checks behave nominally
- 30 smoke runs (seeds 1000–1029; labels and portfolio returns permuted; dev only).
- Canary failures: ridge 1/30, hgb 0/30; runs invalidated by chance 1/30. Any primary Holm p < 0.05: 2/30 (nominal 5%).
- Canary IC SD across seeds 0.006–0.007, inter-canary correlation 0.39.
- The seed-12345 failure (−0.0165, −0.0174) is a ≈ 2.7–2.9 SD chance draw; no evidence of a leak. Canary rule kept unchanged.

## 2026-12-07 — E02 pre-registration frozen
- The project owner approved freezing on the 30-seed smoke evidence (29/30 shuffled runs pass every check), although the
  default-seed smoke run failed its canaries by chance. `E02_preregistration.md` is frozen at the commit that adds it,
  together with the matching code (unchanged since `506aff4`). The real-label run has not been started.

## 2026-12-07 — E02 real-label run (dev only): valid, no signal
- Run at clean commit `f5c1c29` (protocol code unchanged since freeze `a4bb468`). Holdout untouched.
- **Validity:** canaries −0.0062 [−0.0274, +0.0163] and −0.0003 [−0.0167, +0.0170]; positive control +0.572; shift control −0.653
  vs −0.002. All pass.
- **No criterion met.**
  - H1: 0 of 8 Holm-significant (lowest raw p 0.097, reversal_5d H = 5, IC +0.0355).
  - Economic: no candidates.
  - Learned vs rule: all four paired differences negative, all CIs include 0.
- **Pre-registered decision:** no signal, inconclusive below the detectable IC. Close direction research on these 30 assets.
  Buying broader data is a judgment call.
- **Power overstated:** realised SE 0.011–0.021 vs 0.0078 assumed (common factors across the 30 assets; overlapping H = 5 labels).
  Realised minimum detectable IC ≈ 0.045 (H = 1) and 0.05–0.08 (H = 5).
  - Lesson for any later experiment: the global-permutation smoke null does not reveal this. Its SD of the mean IC across 30 seeds
    is 0.0084, close to the naive 0.0078, because shuffling labels across all rows destroys the cross-asset dependence.
  - A realistic power estimate needs a null that keeps each session's cross-section intact, e.g. permuting whole sessions'
    label vectors in time, or a block bootstrap of per-session ICs from a placebo score.
- The reversal rules' real economics match the disclosed smoke exposure; they are reported as exploratory.

## 2026-12-20 — E03 frozen and run (dev only): ridge beats HAR at H = 1, driven by earnings days
- Pre-registration frozen at `e191b83` (owner approval); real run at that commit, no deviations. Holdout untouched.
- **Validity:** all five controls pass (positive, planted +62.6%, both canaries, shift).
- **Primary:** ridge vs har at H = 1: median per-session QLIKE improvement +6.8% [+3.0, +9.4], Holm p 0.002 → material.
  hgb H = 1, ridge H = 5, hgb H = 5: no significant difference.
- **Exploratory:** without own-earnings rows, ridge H = 1 falls to +1.5% [−0.9, +4.6]. The win is mostly the earnings calendar.
- Calibration good for all models; HAR under-covers on event days. Risk targeting: small differences (ridge 0.235, har 0.244).
- Recommended next (owner): pre-registered HAR-with-event-dummies vs ridge before any neural model.

## 2026-12-20 — E04 frozen and run (dev only): ridge ≈ HAR with event dummies
- Owner added control 2b (earlier-shift) before freezing; frozen code `c318a06`, pre-registration `8e712b0`. Holdout untouched.
- **Validity:** all pass (harx vs har on earnings rows −91.5% loss; later/earlier misdated flags keep −1.7% / −2.2%; reuse exact).
- **Primary:** ridge vs harx, H = 1: median +1.2% [−1.1, +3.2], p 0.27 → no significant difference. Decision row "Otherwise".
- This confirms E03's exploratory suggestion on the same data; not an independent finding.
- HAR-X is the risk component (earnings +1.23 log variance, FOMC +0.48, CPI/NFP +0.17). No neural volatility model on this data.
