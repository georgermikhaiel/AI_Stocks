# E02 — Daily cross-sectional signal net of costs: PRE-REGISTRATION (FROZEN)

Status: **FROZEN** at the commit that adds this file. No E02 model has been run on real labels, and no relationship
between daily features and daily labels has been computed. The code that implements this protocol is
`scripts/run_e02.py` and `src/aistocks/{daily,e02,dividends,e01}.py` as of this commit; any later change to them before
the real run must be listed as a deviation. Freeze approved by the project owner on 2026-12-07, on the evidence of the
30-seed smoke study, although the single default-seed smoke run failed its canaries (see "Smoke runs and exposure record").
The draft (`E02_preregistration_DRAFT.md`) is kept unchanged as history.

## Why this experiment (link to the goal)
The project goal is a stock signal that survives trading costs. E01 found a real intraday cross-sectional reversal
(rank IC ≈ 0.010–0.016), but its edge per trade was far below cost (break-even ≤ 0.52 bp one-way). A daily horizon is
the cheapest remaining route to that goal: one rebalance per day, and larger moves per holding period (E00: σ ≈ 110 bp per
session vs 43 bp per hour). Volatility forecasting was considered and not chosen. It would very likely "succeed" as a forecast,
but it does not produce a directional signal, and its economic use here (volatility-timing SPY) cannot be tested with 3.25
years of one-regime data (Sharpe SE ≈ ±0.55).

## Decision it informs
**Whether to spend money on a broader, survivorship-bias-free daily universe** (report §4.4 Step B), or to close
direction-prediction research. A 30-asset test cannot settle that by itself (see Power), so each outcome maps to a recommendation:

| Outcome | Recommendation |
|---|---|
| Run invalid (any control fails) | Fix and re-run under this same pre-registration before interpreting anything |
| Economic criterion met and the hindsight check passes | Ask for a quote for broader daily data and test breadth. The holdout stays locked |
| Signal exists, economic criterion fails | Close daily direction research on this universe. Broader data is justified only if the break-even CI upper bound reaches 2.5 bp |
| No signal (H1 fails) | Inconclusive for IC below ~0.03. Close direction research on these 30 assets. Buying broader data becomes a judgment call this result neither supports nor rules out |

## Prerequisites — status
| # | Item | Status |
|---|---|---|
| 1 | Dividends as entitled cash (feed verified unadjusted; `docs/03_corporate_actions.md`) | Done, commit `5f9cef5` |
| 2 | Split handling verified in the feed before building daily bars (`split_feed_validation.json`) | Done: prices OK; volume across splits unreliable → mask (below) |
| 3 | Daily-bar builder, dividend-aware features, entitlement-aware labels (`daily.py`) | Done, with oracle, causality, mutation tests |
| 4 | Per-row OOS scores saved by the runner (`data/processed/E02_oos_scores.npz`) | Done |
| 5 | Tests E01 lacked: selection on validation only and refit on train+val; bootstrap p-values; controls that can fail | Done (`tests/test_daily_e02.py`) |
| 6 | Ridge grid extended; all grids fixed below | Done |

## Question
Using daily information from the 30 assets, is there out-of-sample predictability of next-day and next-week
cross-sectional relative returns that is large enough to survive realistic opening-auction costs?

## Data
- Development sessions only: 2023-04-03 … 2026-07-09, 819 sessions. Split-adjusted 1-minute bars → daily bars.
- Dividends are added as cash.
- The holdout is untouched (guarded loader; no corporate-action data collected for it).

## Daily bars and timing (`src/aistocks/daily.py`)
- **open_d:** the first regular-session bar's open, but only if that bar starts within 5 minutes of 09:30; otherwise missing.
- **close_d:** the close of the last regular-session slot.
- **Decision:** after close_d, using information up to close_d only.
- **Entry:** open_{d+1}. **Exit:** open_{d+1+H}.
- **Dividend rule:** a position is entitled iff entry_session < ex_session ≤ exit_session, and shorts pay. So:
  - `ret_1d = log((close_d + div_d) / close_{d−1})` and `overnight = log((open_d + div_d) / close_{d−1})` include the dividend;
  - `intraday = log(close_d / open_d)` does not;
  - `label_H(d) = log((open_{d+1+H} + cash) / open_{d+1})`, where cash = dividends with ex-date in (d+1, d+1+H].

## Design
- **Horizons:** H = 1 and H = 5 sessions.
- **Regression target:** label_H, cross-sectionally demeaned per decision session.
- **Inputs (20, identical for both learned models, no asset identifier):**
  - Own (8): `ret_1d`, `ret_5d`, `ret_20d` (sums of ret_1d); `overnight`; `intraday`; `rv_5d`, `rv_20d` (root mean of
    daily realised variance from 1-minute returns); `relvol` = log(dollar volume_d / mean over d−20..d−1).
  - **relvol** is set to missing whenever the asset has a split ex-date in d−20..d (147 rows). Feed volume across splits is unreliable.
  - Cross-sectionally demeaned (7): the same, except `rv_5d`.
  - Market (3): SPY `ret_1d`, `ret_5d`, `rv_20d`.
  - Events (2): CPI/NFP on session d+1; FOMC on session d+1 (published calendar).
- **Models (4):**
  1. `reversal_1d`: score = −ret_1d.
  2. `reversal_5d`: score = −ret_5d.
  3. `ridge`: standardised on the fitting data; **alpha ∈ {0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6}**.
  4. `hgb`: scikit-learn HistGradientBoostingRegressor, learning rate 0.05, l2 1.0, no early stopping, random_state 0.
     **max_leaf_nodes 15 × min_samples_leaf ∈ {100, 400}; iterations ∈ {25, 50, 100, 200}**.
  - Hyperparameters are chosen only by the mean rank IC on the validation sessions; the model is then refit on train + validation.
  - The two reversal rules are closely related scores and will be read as one family of evidence.
- **Primary tests:** 4 models × 2 horizons = **8**, Holm-corrected.
- **Walk-forward:** expanding window; first test session 250; 126-session test blocks; validation = last 20% of history.
  **Embargo of H + 1 sessions** between train | validation | test. Every training or validation label is then realised
  before the next block's first decision, which is tested for the runner's actual folds.

## Validity controls (all at H = 1; the run is invalid unless every one behaves as stated)
1. **Shuffled-label canaries:** ridge and hgb trained on labels permuted within the fitting data. The OOS IC 95% CI must
   include 0. These catch evaluation-path leaks only.
2. **Positive control:** ridge with one extra input equal to the label plus equal-variance noise. The OOS mean IC must be **> 0.2**.
3. **Shift control:** `reversal_1d` recomputed from session d+1's return (future information). Its mean IC must differ
   from `reversal_1d`'s by **more than 0.05** in absolute value. It is not applicable in smoke mode, where the labels are
   permuted and nothing can relate to them.

## Evaluation (out-of-sample sessions only)
- **Same rows for every model:** a decision row counts only if all four models have a finite score and the label is finite.
  Every daily decision is a traded decision (H = 1: rebalance daily; H = 5: one tranche per day), so the IC and economics describe the same decisions.
- **Primary:** mean per-session rank IC, with a 95% stationary block bootstrap CI (mean block 10, 2,000 resamples) and a
  two-sided centred p-value; Holm over the 8 tests.
- **Economic:** dollar-neutral tercile portfolio, gross 1.
  - H = 5 uses five staggered tranches of 1/5 gross each. Tranche weights are held constant (rebalanced daily to target),
    which slightly overstates turnover.
  - Weights depend only on the score and on whether the asset has an opening print at entry (known at that time).
  - Economics run over the OOS decision sessions whose holding period closes inside the sample (d ≤ S − 3,
    `closable_sessions`). A held position with no exit price contributes 0 and is counted (`missing_period_returns`;
    0 in the smoke runs).
  - Daily periods run open to open with entitled dividend cash.
  - Costs: 1, 2.5 and 5 bp one-way on traded notional.
  - Reported: break-even one-way cost (Σ gross / Σ turnover) with a stationary-bootstrap CI; Sharpe (√252);
    arithmetic annualised net return (mean daily × 252) with a CI; turnover per day.
- **Learned model adds value:** paired per-session IC difference, ridge or hgb minus the better rule at the same horizon,
  on the same rows, with a stationary block bootstrap CI. Scores are saved, so this cannot go missing again.
- **Hindsight check (pre-specified):** any model and horizon that meets the economic criterion is re-evaluated with
  **NVDA, GOOG and META** excluded. These are the three highest development-period buy-and-hold total returns (log 1.98, 1.23, 1.09),
  computed from prices and dividends alone (`E02_daily_bar_validation.json`).

## Success criteria (stated in advance)
- **Signal exists:** at least one of the 8 tests has Holm p < 0.05.
- **Economically interesting:** a test passing H1 with break-even one-way cost ≥ **5 bp** (2× the 2.5 bp central assumption),
  *and* an annualised net return CI at 2.5 bp one-way that excludes 0, *and* a positive net-return point estimate at 2.5 bp in the hindsight check.
- **Learned model adds value:** ridge or hgb beats the better rule at the same horizon, with a paired CI excluding 0.

## Power (computed in advance, from null-distribution facts only)
- Under the null, the per-session rank IC across 30 assets has SD ≈ 1/√29 ≈ 0.186.
- With ~567 OOS sessions, the SE of the mean is ≈ 0.0078 at H = 1, and up to ≈ 0.017 at H = 5 if overlapping labels inflate the variance 5×.
- With Holm over 8 tests, the minimum detectable IC at 80% power is **≈ 0.028 at H = 1** and roughly 0.03–0.06 at H = 5.
- Effects the size E01 found intraday (0.01–0.016) would not be reliably detected, so a null result is weak evidence.

## Validation completed before freezing (data quality only; no feature–label relationship computed)
- **Splits** (`split_feed_validation.json`):
  - The raw feed jumps by exactly −log(ratio) at each of the 7 ex-date opens (error ≤ 0.011). Adjusted gaps are ordinary.
  - Pre-market on the ex-date is already on the new basis and prior-day after-hours on the old one, so the date rule in `adjust_splits` is right.
  - No intraday mixed basis. No other split-like jumps (> 0.25) anywhere.
  - Volume across splits is inconsistent with a clean share basis (5 ETFs ~1× shares after a 2:1 split, vs ~1.4× expected) → relvol masked.
- **Daily bars** (`E02_daily_bar_validation.json`):
  - 819 × 30. Every open is within 5 minutes of 09:30, and no close is stale.
  - Returns on split ex-dates are ordinary (−1.0% to +1.8%). The largest |ret_1d| is UNH on 2025-04-17 (−22%, a real guidance cut).
  - All 380 ex-dates change ret_1d by exactly log((close + div)/close), to 3e-16, and no other day is affected.
  - The last labels exit on 2026-07-09 (inside dev).
- **Tests:** 102 pass. `tests/test_daily_e02.py` covers:
  - the daily-bar oracle and late-open rule;
  - dividends in features and labels, both entry cases, a short across the ex-date in the portfolio, and no double count;
  - causality, scale invariance and the split mask;
  - the runner's embargo, tranches, selection-on-validation and refit, and bootstrap p-values;
  - that both controls fire;
  - an end-to-end synthetic run (same rows, scores only on test sessions, planted reversal found, smoke mode destroys it).
  - Four dividend mutations and one embargo mutation are each caught.
- **E01 unchanged:** the grid parameters added to `fit_ridge`/`fit_hgb` default to E01's grids. Fold-1 ridge and hgb scores at
  h = 60 are identical to the saved replay (difference 0.0).

## Known limitations, accepted in advance
- **Universe and regime:** 30 hindsight-selected assets, about half of them correlated ETFs (effective breadth ~8–12). One market regime.
- **Costs:** proportional only, with the opening auction at 2.5 bp one-way centrally. No quote data to calibrate this; short borrow costs are ignored.
- **Dividends:** 20 symbols have a single dividend source. The price-feed check cannot verify individual amounts for low-power
  symbols (XLK, UNH, XLY, IWM) or detect distributions missing from the source.
- **Volume:** EQUS.MINI volume is partial-venue, and volume across splits is unreliable (masked).
- **Tranches:** weights held constant within a tranche (slightly conservative turnover).

## Trial accounting
8 primary tests and 4 control runs are logged in `TRIALS.csv`. Inner hyperparameter configurations are recorded in the results JSON.
They count toward the cumulative trial total (E01: 27) for any later deflated-Sharpe calculation.

## Smoke runs and exposure record (before freezing)
- **Smoke mode** (`run_e02.py --smoke`) permutes the labels globally *and* the open-to-open portfolio returns across all
  (session, asset) cells, so neither the IC nor the economics carry real information.
- **Exposure, disclosed.** The first smoke run (2026-12-07) permuted only the labels. Its portfolio economics therefore used real
  returns, and the two label-free rules' real OOS break-evens were seen: reversal_1d −0.07 bp (H = 1) and 1.16 bp (H = 5);
  reversal_5d 1.39 bp (H = 1) and 11.50 bp (H = 5). Their Sharpe ratios and net returns were not inspected.
  The success criteria above were written before this and are unchanged. **The economic results of `reversal_1d` and `reversal_5d` are
  therefore not blind and will be reported as such.** In that same run, ridge and hgb trained on permuted labels showed
  11–13 bp break-even at H = 5 on real returns, i.e. break-even alone is noisy at H = 5. The other two economic conditions
  carry the protection. No IC result was exposed.
- Second smoke run (fixed smoke mode): positive control +0.575, all primary Holm p ≥ 0.90, and both canaries outside their
  CIs (−0.0165, −0.0174). This led to the multi-seed false-alarm study below.
- **Multi-seed false-alarm study** (`scripts/diagnostics/smoke_multiseed.py` → `E02_smoke_multiseed.json`; 30 independent
  smoke runs, seeds 1000–1029, dev data only):
  - Canary failure rate: ridge 1/30, hgb 0/30. Runs invalidated by chance: 1/30 (3%).
  - Runs with any primary Holm p < 0.05: 2/30 (7%; nominal family-wise rate 5%).
  - Canary ICs vary across seeds with SD 0.006–0.007 and correlation 0.39.
  - Conclusion: the validity checks behave at their nominal rates under the null, so the seed-12345 canary failure was a rare
    chance draw (≈ 2.7–2.9 SD), not a leak.
  - **The canary rule is kept unchanged.** It is not loosened after the failure.
  - The real run draws its canary permutations fresh: without the smoke permutations, its RNG sequence differs.
