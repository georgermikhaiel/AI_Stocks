# E03 — Volatility forecasting: does learning beat HAR? PRE-REGISTRATION (FROZEN)

Status: **FROZEN** at the commit that adds this file. Freeze approved by the project owner on 2026-12-20. No learned
E03 model (`ridge`, `hgb`) and no HAR model has been fitted on real targets, and no learned or HAR forecast has been
compared with realised volatility. The code that implements this protocol is `scripts/run_e03.py`,
`src/aistocks/{e03,volatility}.py` and the earnings table (`data/events/earnings.csv`, built by
`scripts/corporate_actions/build_earnings_table.py`) as of this commit; any later change to them before or after the
real run must be listed as a deviation. The draft (`E03_preregistration_DRAFT.md`) is kept unchanged as history.
Numbering: the roadmap's original E03 (zero-shot benchmark of pretrained time-series models for *returns*) is dropped
with the direction track (`docs/04_direction_research_closeout.md` §3); this experiment takes the number.

**Exposure record (what real development data has been seen before freezing):**
- Power runs (`E03_power.json`): QLIKE of the unfitted baselines `rw`, `ewma(0.94)` and `ewma(0.97)` against real
  targets, as the protocol prescribes. These reveal how the baselines perform, not the tested comparisons.
- Smoke runs (`E03_smoke_results.json`): targets and secondary realised returns permuted; nothing real relates the
  forecasts to what they are scored against. Observation: under permutation, pooled models beat per-asset HAR by ≈ 2%
  (estimation noise in 30 separate regressions); this is a property of the null, not a result.
- Design changes made after the power run (median primary, planted-signal noise) are recorded in the sections below.

## Why this experiment (link to the goal)
Direction prediction on these 30 assets is closed (E01, E02). Two goals remain:
1. **Does a learned cross-asset model add anything over a strong simple baseline?** E01–E02 could not answer this with power,
   because there was almost no signal to learn. Volatility is strongly predictable, so here the comparison has real power.
2. **A system that knows when it lacks information.** A calibrated forecast of next-day risk is the component that tells a
   later decision layer how wide its uncertainty is (position sizing, abstention).

Volatility-timing *returns* (e.g. volatility-managed SPY, Moreira & Muir 2017) is **not** tested: with 3.25 years of one
regime, the Sharpe ratio SE is ≈ ±0.55. Economic use is assessed only through risk-targeting accuracy, which has power.

## Decision it informs
| Outcome | Recommendation |
|---|---|
| Run invalid (any control fails) | Fix and re-run under this pre-registration before interpreting anything |
| A learned model beats HAR materially (criterion below) | The learned forecaster becomes the project's risk component. Next: one small cross-asset neural volatility model against it (one run plus at most one revision), then calibration work |
| Learned models do not beat HAR | HAR (per asset) is the risk component. Learned/neural forecasting is not pursued further on this data. The project's remaining choice is a write-up and stop, or a broader-data purchase (owner's decision) |

## Question
Using information available at the close of session d, how well can the realised volatility of sessions d+1 (H = 1) and
d+1 … d+5 (H = 5) be forecast out of sample for each of the 30 assets? Does a pooled learned model with cross-asset and
event inputs beat a per-asset HAR model?

## Data
- Development sessions only: 2023-04-03 … 2026-07-09, 819 sessions. Split-adjusted 1-minute bars. The holdout is untouched.
- **Realised variance (target and inputs):** regular session only, from 5-minute log returns of last-trade prices on a
  5-minute grid from 09:30, **averaged over the five 1-minute grid offsets** (subsampling). 1-minute RV (used as an E02
  feature) is inflated by microstructure noise; 5-minute RV is the standard compromise (Liu, Patton & Sheppard 2015).
  - Missing minutes: the grid uses the last observed price. A session's RV is **missing** for an asset if fewer than 80% of
    its 5-minute intervals contain a trade (relevant for DIA, XLRE, EEM, COST), or if the opening print is later than 5 minutes.
  - Early-close sessions use their shorter grid. RV is not rescaled for session length; an early-close indicator is an input.
- **Overnight return:** log(open_d / close_{d−1}) with dividend cash, as in E02.
- **Events:** CPI/NFP and FOMC dates (`data/events/macro_events.csv`). **Earnings dates for the 15 single stocks: prerequisite
  (see below).**

## Targets
- `y_1(d) = log RV²_{d+1}`; `y_5(d) = log( mean of RV² over d+1 … d+5 )`.
- Models are fitted on the log scale and converted to a variance forecast with a smearing correction:
  `F = exp(ŷ) × mean(exp(residual))`, the mean taken over each model's own fitting residuals (Duan 1983). For non-log
  baselines (random walk, EWMA), F is the variance directly.

## Models
Inputs at decision d use sessions ≤ d only.

| # | Model | Fitted on | Inputs / rule |
|---|---|---|---|
| 1 | `rw` | — | F = RV²_d (H = 1); mean RV² over d−4 … d (H = 5) |
| 2 | `ewma` | — | Exponentially weighted RV², λ = 0.94 |
| 3 | `har` (**baseline**) | per asset, OLS | log RV²_d, log mean RV² over 5 and 22 sessions (Corsi 2009, log form) |
| 4 | `har_pooled` | all assets, OLS | same as `har`; diagnostic only, separates pooling from extra inputs |
| 5 | `ridge` | all assets | 3 HAR terms + extras (below); standardised; α ∈ {0.1, 1, 10, 100, 1e3, 1e4} |
| 6 | `hgb` | all assets | same inputs as ridge; HistGradientBoostingRegressor, learning rate 0.05, l2 1.0, max_leaf_nodes 15, min_samples_leaf ∈ {100, 400}, iterations ∈ {50, 100, 200, 400}, random_state 0, no early stopping |

**Extras (ridge and hgb):** log(|overnight_d| + 1e-4); min(ret_1d, 0) (leverage effect); log(|intraday_d| + 1e-4);
SPY's three HAR terms; cross-sectional mean of the three HAR terms; relvol (split-masked as in E02); event indicators for
session d+1 (CPI/NFP, FOMC, own earnings if `data/events/earnings.csv` exists); early-close indicator for d+1; four
day-of-week dummies for d+1. Missing inputs are set to 0 after standardisation (ridge) or left missing (hgb). No asset identifier.

**Missing data:** the 5-session HAR term needs ≥ 4 of 5 finite sessions and the 22-session term ≥ 18 of 22 (means over the
finite ones); the 1-session term needs RV²_d. The H = 5 target needs all 5 sessions.

- Hyperparameters are chosen only by mean QLIKE on the validation sessions; the model is then refit on train + validation.
- **Walk-forward (as E02):** expanding window; first test session 250; 126-session test blocks; validation = last 20% of
  history; embargo of H + 1 sessions between train | validation | test.

## Loss and evaluation (out-of-sample sessions only)
- **QLIKE (loss for every test):** L = RV²/F − log(RV²/F) − 1, where RV² is the realised target variance (mean over five sessions for H = 5).
  QLIKE ranks forecasts consistently even with a noisy volatility proxy and penalises under-prediction of risk more (Patton 2011).
- **MSE on variance (secondary):** robust in the same sense, but dominated by a few high-volatility days.
- **Same rows for every model:** a (session, asset) row counts only if every model has a forecast and the target is finite.
- Per-session loss = mean over the assets in that session. Loss differences are tested on this per-session series with a
  stationary block bootstrap (mean block 10, 2,000 resamples), giving a 95% CI and a two-sided centred p-value
  (a Diebold–Mariano-type test that is robust to cross-asset dependence).
- **Primary statistic (revised in draft, see Power):** for each session, the relative improvement
  r_s = 1 − L_s(model) / L_s(har) of the per-session QLIKE; the primary statistic is the **median of r_s over sessions**,
  with a 95% CI and two-sided centred p-value from the same stationary block bootstrap. It answers "does the learned
  model forecast better on a typical session?" and cannot be decided by a handful of shock days. The share of sessions
  with r_s > 0 (win rate) is reported alongside.
- **Primary tests (4):** `ridge` vs `har` and `hgb` vs `har`, at H = 1 and H = 5, median r_s. Holm over the 4.
- **Mean QLIKE (secondary, "crisis-day" result):** the mean per-session QLIKE difference and the relative improvement
  1 − mean QLIKE(model) / mean QLIKE(har), each with a bootstrap CI. On development data about 2% of sessions
  (Apr 2025, Aug 2024) carry 80–90% of this statistic's variance, so it is reported as a stress result resting on about
  ten shock days, not as evidence about typical days.

## Validity controls (H = 1; the run is invalid unless all pass)
1. **Positive control (timing and ranking live):** `har` beats `rw` on QLIKE with a CI excluding 0. This is expected
   with near certainty, so failure means a bug.
2. **Planted-signal control:** `ridge` with one extra input = y_1 + Gaussian noise whose SD equals the SD of pooled
   log-HAR residuals on the fold's fitting data must reduce QLIKE vs `har` by > 30%. (Revised in draft: noise with the
   variance of y_1 itself failed this threshold on synthetic data with a correct pipeline, at 24.5%, because HAR already
   explains most of y_1's variance; the planted input then adds less information than the threshold assumes.)
3. **Shuffled-target canaries:** `ridge` and `hgb` trained on targets permuted across all (session, asset) rows of the
   fitting data must **not** beat a constant forecast equal to the training grand mean (smeared): the upper end of the CI
   of QLIKE(canary) − QLIKE(grand mean) must be ≥ 0. Shuffling only in time would not work: lagged RV still identifies
   each asset's volatility level, so a time-shuffled canary legitimately beats a constant forecast on real data.
   These catch evaluation-path leaks only.
4. **Shift control:** `har` refit with inputs from session d+1 (one-session look-ahead) must reduce QLIKE vs `har` by > 20%.
- Controls 1 and 4 are not applicable in smoke mode (permuted targets: nothing real relates to them).

## Secondary (pre-specified, reported, not success criteria)
- **Calibration** ("knows when it lacks information"): z = intraday_{d+1} / sqrt(F), with F scaled to the open-to-close
  return variance by a per-asset factor estimated on fitting data. Report coverage of the central 50% and 90% intervals,
  overall, by asset type, and on event vs non-event days.
- **Risk targeting (H = 1):** for each asset separately, and for SPY on its own, a daily position sized to 10% annualised
  volatility using each model's forecast (open-to-open returns; per-asset total-variance scaling factor estimated on fitting
  data; no leverage cap). Report the RMSE over calendar months of log(realised / target) volatility: the mean across assets,
  and SPY. Returns and Sharpe ratios are not reported as evidence.
- **Attribution:** `har_pooled` vs `har` (pooling) and `ridge` vs `har_pooled` (extra inputs), QLIKE at both horizons.
- **By segment:** QLIKE improvement for ETFs vs single stocks, event vs non-event days, and rows in the top decile of the `rw` forecast (defined ex ante).

## Success criteria (stated in advance)
- **Learned model beats HAR:** at least one of the 4 primary tests has Holm p < 0.05 favouring the learned model **and** a
  median per-session relative QLIKE improvement of at least **3%** at that horizon. Smaller statistically significant gains are reported as
  "detectable but not material".
- **HAR beats the learned models:** reported in the same way. It does not invalidate the run.

## Power
The E02 lesson applies: a null that shuffles labels across all rows understates the SE when assets share common factors.
Before freezing, the SE of the mean per-session QLIKE difference will be estimated **without any learned model**, from the
difference between two baselines (`ewma` − `rw`) on development data, by stationary block bootstrap. This exposes how the
baselines perform, not the tested comparison. The minimum detectable relative improvement (80% power, Holm over 4) will
then be stated here. If it exceeds 3%, the criterion or the design will be revised *before* freezing.

**Results (`E03_power.json`, 80% power, Holm over 4, z = 3.34):**

| Proxy pair | Statistic | MDE H = 1 | MDE H = 5 |
|---|---|---|---|
| ewma − rw (as drafted) | mean QLIKE, relative | 55% | 28% |
| ewma(0.94) − ewma(0.97) | mean QLIKE, relative | 23% | 22% |
| ewma(0.94) − ewma(0.97) | **median r_s (primary)** | **8.6%** | **12.6%** |

The mean-QLIKE design was revised because per-session differences are extremely heavy-tailed (kurtosis 244 / 96; top 2%
of sessions carry 91% / 78% of the variance). The median primary cuts the detectable effect by about 2–3×, but it
**still exceeds the 3% materiality bar**: gains between 3% and roughly 9–13% may go undetected.

**Decision (owner, accepted before freezing):** the design is kept. E03 is powered to detect a median per-session
improvement of about 9% (H = 1) and 13% (H = 5). The 3% bar remains the threshold for calling a *detected* gain
material. A null result is reported as "no large gain detected (below ≈ 9% / 13% not ruled out)", never as "learning
does not help". The only lever that would close the gap is more independent data (more assets or history), which is
out of scope for E03.

## Prerequisites — status
| # | Item | Status |
|---|---|---|
| 1 | 5-minute subsampled RV builder with oracle, gap, early-close and causality tests | Done (`src/aistocks/volatility.py`, `tests/test_volatility_e03.py`) |
| 2 | Earnings dates for the 15 single stocks from SEC 8-K item 2.02 filing times (data.sec.gov), development window only, holdout-guarded as for dividends | Done. `data/events/earnings.csv`: 210 scheduled quarterly releases (14 per stock), mapped to the first session that trades on them (`scripts/corporate_actions/fetch_earnings_sec.py`, `build_earnings_table.py`, `tests/test_earnings_table.py`). 22 unscheduled item-2.02 filings (Tesla delivery reports, interim updates) are excluded by a fixed rule, because their dates were not known at decision d. XOM is pinned to its original CIK 34088. Smoke run with the earnings input: all applicable controls pass |
| 3 | E03 runner with smoke mode that permutes the **targets and the realised variances used in every secondary metric** | Done (`src/aistocks/e03.py`, `scripts/run_e03.py`). Real-data smoke run: all applicable controls pass. Note: in smoke mode the 4 primary tests all favour the learned models (≈ 2% QLIKE) because per-asset HAR pays estimation noise that pooled models avoid (`har_pooled` shows the same gain); smoke therefore checks the controls, not the primary tests' false-positive rate |
| 4 | Controls that can fail, tested on synthetic data | Done (`tests/test_e03.py`): each control is shown to fail when its failure condition is planted. Planted-signal noise revised (see control 2) |
| 5 | Power estimate from the baseline-difference null | Done; see Power. Gap above 3% accepted by the owner; nulls are reported with the detectable size |

## Known limitations, accepted in advance
- One regime (2023–2026), with two volatility shocks (Aug 2024, Apr 2025). Rare high-volatility episodes dominate the losses.
- Partial-venue feed (EQUS.MINI): last-trade prices from a subset of venues; more noise for thinly covered symbols.
- Regular-session RV ignores overnight variance in the target; overnight risk enters only via inputs and the scaling factor.
- 30 assets, about half correlated ETFs.

## Trial accounting
4 primary tests, 4 controls and the diagnostic/secondary comparisons are logged in `TRIALS.csv`. Cumulative trials before E03: 40.

## References (not yet re-verified in this project)
Corsi (2009) *J. Financial Econometrics* 7(2) — HAR-RV · Patton (2011) *J. Econometrics* 160(1) — robust loss functions ·
Liu, Patton & Sheppard (2015) *J. Econometrics* 187(1) — "Does anything beat 5-minute RV?" · Duan (1983) *JASA* 78 — smearing ·
Moreira & Muir (2017) *J. Finance* 72(4) — volatility-managed portfolios.
