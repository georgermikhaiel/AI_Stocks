# E04 — Does ridge beat HAR once HAR knows the calendar? PRE-REGISTRATION (FROZEN)

Status: **FROZEN.** Freeze approved by the project owner on 2026-12-20. Frozen code: commit `c318a06`
(`scripts/run_e04.py`, `src/aistocks/e04.py`, with `src/aistocks/e03.py`, `scripts/run_e03.py` and E03's saved forecasts
from frozen commit `e191b83`). Any later change to them must be listed as a deviation. No `harx` model has been fitted on
real targets. The draft (`E04_preregistration_DRAFT.md`) is kept as history.

**Exposure record:** E03's results and exploratory table (which suggest the answer, see "Honest limitation"); E04 smoke
runs on permuted targets only. Controls 1, 2 and 2b are not applicable in smoke mode (no real earnings-day gain exists
under permutation).

## Why this experiment
E03 (`E03_results.md`) met its criterion once: pooled `ridge` beat per-asset HAR at H = 1 by a median +6.8% per session.
An exploratory check showed the gain is almost entirely on stocks' own earnings days; without them it falls to +1.5%
[−0.9, +4.6]. HAR, as pre-registered in E03, had no event inputs. The open question is whether ridge adds anything
**beyond the event calendar**, which decides whether a neural volatility model is worth building.

## Decision it informs
| Outcome | Recommendation |
|---|---|
| Run invalid (a control fails) | Fix and re-run under this pre-registration |
| `ridge` beats `harx` materially (criterion below) | Ridge stays the risk component; the neural step from E03's decision table goes ahead |
| Otherwise | `harx` (simpler, interpretable) becomes the risk component. No neural volatility model on this data. Remaining project choices: forward test (incl. the Claude event-lookup idea), write-up, or broader data (owner) |

## Honest limitation, accepted in advance
This is **not a blind test.** It uses the same development data as E03, and E03's exploratory table already suggests
the answer (`harx` should roughly match `ridge`). It can confirm or refute that suggestion with a pre-stated rule, but a
confirmation here is weaker than an independent one. The only untouched data is the holdout (90 sessions, too few for
this comparison at useful power, see Power); it is **not** used.

## Models (H = 1 primary; H = 5 secondary)
- `ridge`: **E03's out-of-sample forecasts, reused unchanged** from `data/processed/E03_oos_forecasts.npz` (frozen code
  `e191b83`). No refit, so nothing about ridge can be tuned here.
- `harx` (**the new baseline**): pooled OLS on the log scale, smeared as in E03, with inputs: the three HAR terms;
  `earnings_next` (own earnings on session d+1, `data/events/earnings.csv`); `macro_next` (CPI/NFP); `fomc_next`;
  `early_close_next`. Pooled, because each stock has only ≈ 4–14 earnings in any fitting window, too few for a per-asset
  earnings coefficient. E03 found pooling itself irrelevant at H = 1 (+1.8% [−4.2, +8.0]).
- `harx_asset` (secondary): per-asset HAR terms and intercept, plus the same four event dummies with coefficients
  **shared across assets** (estimated jointly by OLS with asset-specific HAR terms).
- `har`: E03's per-asset HAR, reused, for reference.
- Same walk-forward folds, embargo, row filter and loss as E03. `harx` has no hyperparameters (no validation step).
- For H = 5 (secondary), the event dummies count events in sessions d+1 … d+5 (`earnings_next5` etc.).

## Primary test (one)
- Statistic: median over sessions of r_s = 1 − L_s(ridge) / L_s(harx), per-session QLIKE, same rows as E03's
  evaluation (H = 1). Stationary block bootstrap (mean block 10, 2,000 resamples), 95% CI, two-sided centred p-value.
- **Ridge beats HAR-X materially:** p < 0.05, r median > 0 **and** ≥ 3%.
- **HAR-X beats ridge:** p < 0.05 with r median < 0; reported, leads to the same "otherwise" row.

## Validity controls (H = 1; run invalid unless all pass)
1. **Positive (event input is live):** on rows with `earnings_next` = 1, `harx` beats `har` on mean QLIKE with a CI
   excluding 0. (E03's ridge result implies a large effect; failure means an input or timing bug.)
2. **Shift control (event timing):** `harx` refit with `earnings_next` moved one session *later* (flag on d+2 instead of
   d+1) must lose at least half of its earnings-row gain over `har`. Shows the gain depends on the right date.
2b. **Shift control, earlier (event timing):** `harx` refit with `earnings_next` moved one session *earlier* (the real
   event on session e flagged as e − 1) must likewise lose at least half of its earnings-row gain over `har`. Together
   with control 2 this shows the gain depends on the exact day, in both directions. (Added before freezing at the
   owner's request.)
3. **Reuse integrity:** the reused `ridge` and `har` forecasts reproduce E03's reported primary statistic
   (+0.068 for ridge vs har, H = 1) to 3 decimals.

## Secondary (reported, not criteria)
- `harx` vs `har` and `ridge` vs `harx` on: non-event rows only; earnings rows only; ETFs vs single stocks; mean QLIKE.
- `harx_asset` vs `harx`; H = 5 versions of the primary comparison.
- Calibration (50/90% coverage) and risk-targeting RMSE for `harx`, as in E03.
- Fitted event coefficients (log-variance jump on earnings days, macro days) per fold.

## Power
From E03's exploratory non-earnings comparison (ridge vs har, H = 1), the block-bootstrap SE of the median is ≈ 1.4
points. With one test (z = 1.96 + 0.84 = 2.80) the minimum detectable median improvement is **≈ 4%** at 80% power,
close to the 3% bar. Gains between 3% and 4% may be missed; a null is reported as "below ≈ 4% not ruled out".
(This estimate uses E03 results, which is acceptable for a design calculation but is itself not blind.)

## Prerequisites
| # | Item | Status |
|---|---|---|
| 1 | `harx`, `harx_asset`, five-session event counts, with unit tests (coefficient recovery, causality, pooled-event estimation) | Done (`src/aistocks/e04.py`, `tests/test_e04.py`) |
| 2 | Runner that loads E03's saved forecasts, checks reuse integrity, fits `harx` on E03's folds | Done (`scripts/run_e04.py`); evaluation rows identical to E03's (17,040 / 16,920) |
| 3 | Controls shown to fail on synthetic data (event input removed; wrong date) | Done: positive fails with decoy event dates; both shift controls fail with no shift; reuse integrity fails when the reference differs. Synthetic magnitudes: harx cuts earnings-row loss 88% vs har; one-session-late flags keep −10%, one-session-early flags −13% |
| 4 | Smoke run with targets permuted | Done (`E04_smoke_results.json`): applicable controls pass; reuse reproduces E03's +0.06799 exactly. The smoke primary favours `harx` strongly, by construction: `harx` is refit on permuted targets while `ridge` is reused as fitted on real ones, so smoke checks the controls and plumbing, not the primary test's false-positive rate |

## Trial accounting
1 primary test, 4 controls and the secondary comparisons are logged in `TRIALS.csv`. Cumulative trials before E04: 57.
