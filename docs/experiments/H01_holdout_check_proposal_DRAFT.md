# H01 — One-shot holdout check: does HAR-X beat HAR on earnings days? (PROPOSAL, DRAFT, rev. 2)

Status: **PROPOSAL.** Holdout prices (2026-07-10 … 2026-11-13, `data/holdout_locked/`) have **not** been loaded. Only
SEC filing dates were read (`scripts/forward/build_holdout_calendar.py` → `data/events/earnings_holdout_calendar.csv`).
The owner decides whether to run this. Revised after the quant review (clustering, coefficients, reproducibility).

## Why
E04's finding (HAR's blind spot is scheduled events; a dummy fixes it) was found and confirmed on the same development
data. The holdout is the only untouched data; one narrow, pre-registered test there is an **independent** confirmation.

## Cost
- **The holdout is spent**; afterwards it becomes ordinary history (e.g. HAR inputs for F01 Phase 0).
- The likely answer is already suggested by dev data (HAR-X better on 88% of dev earnings events); the value is
  independence.
- No money; code exists.
- Must run **after** F01 is frozen, so its result cannot steer F01's multipliers.

## Test (to be frozen before loading)
- **Models, fitted once on all development data, not refit:** per-asset `har` and pooled `harx`, coefficients recorded
  in `docs/experiments/F01_harx_coefficients.json` (the same code reproduces E04's walk-forward forecasts exactly).
  HAR inputs for the first holdout sessions use the last 22 development sessions.
- **Events:** 27 scheduled earnings releases on 15 distinct sessions, all 15 stocks (XOM under CIK 2115436), built by the
  E03/E04 calendar rule (a hindsight calendar, same basis as E04; the rule's median day-of-quarter is computed from
  filings from 2026-04 on, not from the development window).
- **Primary:** per-session mean QLIKE reduction `L(har) − L(harx)` over that session's earnings rows; one-sample t-test
  over the 15 sessions, two-sided α = 0.05 (cluster-robust: events on the same session are not treated as independent).
  Success: mean > 0 and p < 0.05.
- **Secondary:** Wilcoxon signed-rank test on the 15 per-session means (robust to heavy tails); session block
  bootstrap CI of the same mean; share of sessions where `harx` is better; all 90 sessions,
  median per-session relative QLIKE `harx` vs `har` (low power, reported only); `harx` 50/90% coverage on event and
  non-event days.
- **Validity:** coefficients file reproduces E04 (already checked); the holdout panel passes the dev panel's integrity
  checks (hash, symbols, 90 sessions); calendar file unchanged since commit.

## Power (dev effect sizes and holdout calendar only; `F01_power_inputs.json`)
Dev earnings sessions (85): mean reduction 1.27, SD 1.01 per session.

| True effect vs dev | Power (t-test, 15 sessions) |
|---|---|
| Same | 0.99 |
| Half | 0.62 |
| Quarter | 0.21 |

Well powered unless the earnings effect has shrunk to about half its dev size or less.

## Decision
| Outcome | Meaning |
|---|---|
| Success | Independent confirmation that HAR-X's event term holds out of sample; F01 proceeds |
| Fail | The dev finding does not transfer; F01 is paused and the risk-model choice reopened |

Either way, once H01 has run the holdout bars are ordinary history (F01 §6).
