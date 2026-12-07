# E01 — Signal existence and economics: PRE-REGISTRATION (FROZEN)

Status: **FROZEN** at the commit that adds this file, before any E01 model output on real labels was examined.
(The only prior run, `--smoke`, used globally permuted labels and is a pipeline check.) The earlier draft
(`E01_preregistration_DRAFT.md`) is kept; the deviations from it are listed at the end.

## Question
Using only lagged price/volume information from 30 US stocks/ETFs (plus a macro-event calendar), is there
out-of-sample predictability of **cross-sectional relative returns** at horizons of 15, 30, 60, 120 minutes and
to-close, and is it large enough to survive realistic trading costs?

## Hypotheses
- **H1:** for at least one (model, horizon) among the 25 primary tests below, the mean per-session rank IC is
  non-zero with Holm-adjusted p < 0.05.
- **H0:** none is.
- **Prior (stated before running):** about 50% that H1 holds. If it does, the effect is expected to be small (|IC| < 0.03),
  with the simple reversal or momentum rules and the learned models in the same range.

## Data
- `data/processed/dev_all_hours.parquet`: development sessions only (2023-04-03 … 2026-07-09, 819 sessions), split-adjusted.
- The holdout is not touched.

## Design
- **Decision grid:** slots 14, 29, 44, … (09:45, 10:00, … ET), up to the second-to-last bar. About 25 decisions per session.
- **Inputs (30 columns, identical for all models):**
  - own features: `ret_{1,5,15,30,60}m`, `ret_since_open`, `gap`, `prev_session_ret`, `rv_{15,60}m`, `relvol_15m`,
    `staleness`, `minutes_since_open`, `minutes_to_close`;
  - cross-sectionally demeaned `ret_5m`, `ret_30m`, `ret_60m`, `ret_since_open`, `gap`, `rv_60m`, `relvol_15m`;
  - market context: SPY `ret_5m`, `ret_30m`, `ret_since_open`, `gap`, `rv_60m`, and QQQ `ret_30m`;
  - event flags: `macro_release_today` (CPI/NFP), `fomc_pending`, `fomc_released`.
  - **No asset identifier**, to avoid learning hindsight-selected per-asset drift.
- **Labels:** forward log return entering at the next bar's open, with exactly h minutes from the actual entry
  (`labels.forward_log_return`). Regression target = the label demeaned across assets at each decision time.
- **Classifier labels (buy/hold/sell):** triple barrier on the SPY-relative path. Barrier
  b = max(2 × 2 bp, 0.5 × rv_60m × sqrt(H/60)), where H is the horizon in minutes.
- **Models:**
  1. `reversal`: score = −ret_15m. No fitting.
  2. `momentum`: score = ret_since_open. No fitting.
  3. `ridge`: standardised on the fitting data; alpha ∈ {0.1, 1, 10, 100, 1e3, 1e4}.
  4. `hgb`: scikit-learn HistGradientBoostingRegressor (LightGBM-style histogram GBDT). Fixed settings: lr 0.05,
     l2 1.0, no subsampling (deterministic). Grid: max_leaf_nodes 31 × min_samples_leaf ∈ {500, 2000};
     iterations ∈ {50, 100, 150, 200, 300}.
  5. `hgb_clf`: the same with HistGradientBoostingClassifier on the 3 classes; score = P(buy) − P(sell).
  - Hyperparameters are chosen **only** by the mean rank IC on the validation sessions (the last 20% of each fold's
    history). The model is then refit on train + validation.
- **Walk-forward:** expanding window. The first test session is 250; test blocks of 126 sessions (5 folds,
  569 OOS sessions); 1-session embargo between train | validation | test.
- **Leakage canaries:** `canary_ridge` and `canary_hgb` at h = 60 are trained on labels randomly permuted within
  the fitting data. **Their OOS IC confidence intervals must include 0, otherwise the run is invalid.**

## Evaluation (all on the 569 out-of-sample sessions)
- **Primary:** mean per-session rank IC (Spearman across assets at each decision, averaged within each session),
  with a 95% stationary block bootstrap CI (mean block 10 sessions, 2,000 resamples) and a two-sided centred
  bootstrap p-value. **Holm correction** across the 25 (model × horizon) tests.
- **Economic (secondary):** a dollar-neutral tercile portfolio (long top third, short bottom third, gross 1).
  - Non-overlapping trades every h minutes from 09:45 (to-close: a single decision at 10:00), flat at each
    session's end. Entries and exits are on the label prices.
  - Costs: one-way 0, 1 and 2.5 bp of traded notional. Reported: break-even one-way cost, annualised net return
    with bootstrap CI, annualised Sharpe (√252), turnover per day.
- **Success (stated in advance):**
  - **Signal exists:** H1 holds.
  - **Economically interesting:** for a model/horizon passing H1, break-even one-way cost ≥ 2 bp (≥ 4 bp round
    trip), *and* its net annual return CI at 1 bp one-way excludes 0.
  - **Learned model adds value:** ridge, hgb or hgb_clf beats the better of reversal/momentum at the same horizon,
    with the paired difference in per-session IC having a bootstrap CI that excludes 0 (secondary analysis, run
    after the main table).
- **Failure / pivot:** if no test passes H1, the intraday cross-sectional direction track is deprioritised.
  Next candidates, per report §11: volatility forecasting, a daily breadth track, or stop.

## Trial accounting
All 25 primary (model, horizon) pairs plus the 2 canaries are logged in `TRIALS.csv`. Hyperparameter
configurations tried inside each fold are recorded in `E01_results.json` (`selections`). They count toward the
deflated-Sharpe trial count if any strategy is ever promoted.

## Known limitations, accepted in advance
- Costs are proportional only: no explicit spread model and no latency beyond the next-bar entry.
- The universe was chosen with hindsight.
- One market regime.
- Dividends are not adjusted. This only affects the `gap` feature on ex-dates.
- The EQUS.MINI volume is from partial venues.

## Deviations from the draft
- LightGBM → scikit-learn HistGradientBoosting (LightGBM needs a system OpenMP library; the algorithm family is the same).
- "Raw vs SPY-beta-residual targets": cross-sectional rank IC is unchanged by subtracting a common market return,
  so a single cs-demeaned target is used. SPY market timing is not tested in E01.
- Monthly refits → semi-annual (126-session) refits, for compute reasons.
- The classifier's decision threshold ("hold" zone) is not tuned. All models share the same tercile portfolio, so
  the comparison is about the information in the scores.
- Seeds 0/1/2: the models are deterministic (no subsampling), so a single run is reported.
