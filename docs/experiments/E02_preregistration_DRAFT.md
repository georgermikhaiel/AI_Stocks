# E02 — Daily cross-sectional signal net of costs: PRE-REGISTRATION (DRAFT, not frozen)

Status: **DRAFT for review.** Nothing in E02 has been run, and no daily-horizon model output or daily-label
statistic has been examined. The draft is frozen by committing a copy as `E02_preregistration.md` after review,
and only once the prerequisites below are done.

## Why this experiment (link to the goal)
The project goal is a stock signal that survives trading costs. E01 found a real intraday cross-sectional reversal
(rank IC ≈ 0.010–0.016) whose edge per trade was an order of magnitude below cost (break-even ≤ 0.52 bp one-way).
A daily horizon is the cheapest remaining route to that goal: one rebalance per day, with forward returns about 2.5× larger
than at 60 minutes (E00: σ ≈ 110 bp per session vs 43 bp per hour). Volatility forecasting was considered and not
chosen: it is very likely to "succeed" as a forecast, but it does not produce a directional signal, and its economic use
here (volatility-timing SPY) cannot be tested with 3.25 years of one-regime data (Sharpe SE ≈ ±0.55).

## Decision it informs
**Whether to spend money on a broader, survivorship-bias-free daily universe** (report §4.4 Step B), or to close the
direction-prediction research. A 30-asset test cannot settle the question by itself (see Power), so the outcome
maps to a recommendation, not a final verdict:

| Outcome | Recommendation |
|---|---|
| Economic criterion met and survives the hindsight check | Ask for a quote for broader daily data and test breadth. The holdout stays locked. |
| Signal exists, economic criterion fails | Close daily direction research on this universe. Broader data is justified only if the break-even CI upper bound reaches the cost assumption. |
| No signal (H1 fails) | Inconclusive for IC < ~0.03. Close direction research on the 30 assets. Buying broader data becomes a judgment call that this result neither supports nor rules out. |
| A canary fails | Run invalid; fix and re-run under the same pre-registration before interpreting anything. |

## Prerequisites (before freezing)
1. **Dividend adjustment.** Daily labels span the overnight, so ex-dividend drops (≈0.3–1.5% for XLU, XLE, XOM, CVX,
   JNJ, …) would contaminate returns and any reversal or gap signal. Source the ex-dates and amounts from issuer or exchange notices,
   add them to `corporate_actions.py` with tests, and record the source in the research log.
2. **Save per-row OOS scores** in the runner, so the paired comparison never depends on a replay again (E01 lesson).
4. Tests that E01 lacked: selection uses validation data only and the refit uses train + validation; `bootstrap_test`
   p-values against a known case; a canary that is shown to fail on a deliberately leaked feature.
5. **Ridge alpha grid extended** to 1e5 and 1e6 (E01 chose the top value, 1e4, in 19 of 25 selections).
3. A daily-bar builder from the 1-minute panel (regular session: first bar's open, last bar's close), with oracle tests.

## Question
Using daily information from the 30 assets, is there out-of-sample predictability of next-day and next-week
cross-sectional relative returns, large enough to survive realistic auction costs?

## Data
Development sessions only (2023-04-03 … 2026-07-09, 819 sessions), split- and dividend-adjusted. Holdout untouched.

## Design
- **Decision:** after the close of session d. **Entry at the open of d+1**, exit at the open of d+1+H. This allows for a
  realistic overnight decision and order at the opening auction.
- **Horizons:** H = 1 and H = 5 sessions.
- **Label:** log(open_{d+1+H} / open_{d+1}), cross-sectionally demeaned for the regression target.
- **Inputs** (identical for all learned models, no asset identifier, lookbacks ≤ 20 sessions): own returns over
  1, 5, 20 sessions; overnight gap of d; intraday return of d; realised vol over 5 and 20 sessions (from 1-minute bars);
  relative volume of d vs the prior 20 sessions; the cross-sectionally demeaned versions of the return/vol inputs; SPY 1- and
  5-session returns and 20-session vol; event flags for session d+1 (CPI/NFP, FOMC).
- **Models (4):**
  1. `reversal_1d`: score = −(close_d / close_{d−1}).
  2. `reversal_5d`: score = −5-session return.
  3. `ridge`: same alpha grid as E01.
  4. `hgb`: same family and grid as E01 regressor (no classifier arm: E01 showed no gain over the regressor-or-rule).
- **Primary tests:** 4 models × 2 horizons = **8**, Holm-corrected. The two reversal rules are closely related scores
  and will be read as one family of evidence, not independent confirmations.
- **Walk-forward:** as E01 (first test session 250, 126-session expanding steps, 20% validation), but with an
  **embargo of H + 1 sessions** between train | validation | test, because labels span H sessions.
- **Leakage controls (E01 review lessons):**
  - *Shuffled-label canaries:* ridge and hgb on within-fit permuted labels at H = 1; OOS CI must include 0. These only
    catch evaluation-path leaks.
  - *Positive control:* a copy of the run with an extra feature equal to the label plus noise must show a large OOS IC
    (> 0.2), proving the pipeline can detect information when it is there.
  - *Shift control:* rerunning `reversal_1d` with its input moved one session forward (i.e. using day d+1) must change the IC
    sharply. This confirms the timing alignment is real and not inert.
  - The run is invalid unless all three behave as stated.
- **Same rows for every model:** a decision row is evaluated only if every model has a finite score there, so ICs
  and paired differences compare identical samples (E01's reversal lacked the first decision).
- **IC on the trading grid:** IC is computed on exactly the decisions the portfolio trades (one per session), so
  the IC and economic results describe the same sample.

## Evaluation
- **Primary:** mean daily rank IC on OOS sessions, with a 95% stationary block bootstrap CI (mean block 10, 2,000 resamples)
  and a two-sided centred p-value. Holm correction over the 8 tests.
- **Economic:** dollar-neutral tercile portfolio, gross 1.
  - H = 1: rebalance daily.
  - H = 5: five staggered tranches, one rebalanced per day.
  - Costs: 1, 2.5 and 5 bp one-way.
  - Reported: break-even one-way cost with bootstrap CI, annualised net return with CI, Sharpe (√252), turnover per day.
- **Learned model adds value:** paired per-session IC difference vs the better rule at the same horizon, stationary
  block bootstrap CI; computed from the saved scores.
- **Hindsight check (pre-specified):** any model and horizon that meets the economic criterion is re-evaluated without the three assets
  with the highest buy-and-hold return over the development period. This list is computed from prices alone before any model runs and
  recorded here at freeze time.

## Success criteria (stated in advance)
- **Signal exists:** at least one of the 8 tests has Holm p < 0.05.
- **Economically interesting:** for a test passing H1, break-even one-way cost ≥ 5 bp (2× the 2.5 bp central
  assumption) *and* the annualised net return CI at 2.5 bp one-way excludes 0 *and* the hindsight check keeps
  the net-return point estimate positive.
- **Learned model adds value:** ridge or hgb beats the better rule at the same horizon, with a paired CI excluding 0.

## Power (computed in advance, from null-distribution facts only)
With 30 assets the per-day rank IC has SD ≈ 1/√29 ≈ 0.186 under the null. Over ~569 OOS sessions the SE of the mean is
≈ 0.0078 at H = 1, and up to ≈ 0.017 at H = 5 if overlap inflates the variance by 5×. With Holm over 8 tests, the minimum detectable IC at 80%
power is **≈ 0.028 at H = 1** and roughly 0.03–0.06 at H = 5. Effects the size E01 found intraday (0.01–0.016) would
**not** be reliably detected. A null result is therefore weak evidence, as written in the decision table.

## Known limitations, accepted in advance
- **Universe:** 30 hindsight-selected assets, about half of them correlated ETFs (effective breadth ~8–12). One market regime.
- **Costs:** proportional only. The opening auction is assumed to cost 2.5 bp one-way centrally; there are no quote data to calibrate this.
- **Volume:** EQUS.MINI volume is partial-venue.
- **Short selling:** availability and borrow costs are ignored. They are small for these names but not zero.

## Trial accounting
8 primary tests + 2 canaries are logged in `TRIALS.csv`. Inner hyperparameter configurations are recorded in the results JSON. They count
toward the cumulative trial total (E01: 27) for any later deflated-Sharpe calculation.
