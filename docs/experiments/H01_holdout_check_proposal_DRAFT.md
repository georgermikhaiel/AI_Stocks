# H01 — One-shot holdout check: does HAR-X beat HAR on earnings days? (PROPOSAL, DRAFT)

Status: **PROPOSAL.** The holdout (2026-07-10 … 2026-11-13, 90 sessions, `data/holdout_locked/`) has **not** been loaded.
Only SEC filing dates (calendar, no prices) were read to count events. The owner decides whether to run this.

## Why
E04's finding, that HAR's blind spot is scheduled events and a dummy fixes it, was found and confirmed on the same
development data. The holdout is the project's only untouched data. A single, narrow, pre-registered test there gives
an **independent** confirmation of the mechanism the risk model relies on.

## What it would cost
- **The holdout is spent.** After this one run it becomes ordinary history (it could then serve as HAR input history for
  the forward test, F01 Phase 0).
- **The likely answer is already known:** on development data HAR-X beat HAR on 88% of earnings events. The value is
  independence, not surprise.
- No money; about an hour of work (the code exists: `run_e03.py`, `run_e04.py`).

## Test (frozen before loading)
- Models fitted once on **all development data** (no refit): `har` (per asset) and `harx` (pooled, four event dummies),
  exactly as in E04. Coefficients written down before the holdout is loaded.
- Rows: holdout sessions on which a stock has its own scheduled earnings release (calendar rule of
  `build_earnings_table.py`; XOM under CIK 2115436 for this window). **27 events** (14 stocks × 2, Costco, NVDA and WMT × 1,
  XOM × 2; 15+ distinct sessions).
- **Primary:** mean per-event QLIKE reduction `L(har) − L(harx)`, bootstrap over events (2,000 resamples), two-sided
  α = 0.05. Success: CI excludes 0 in favour of `harx`.
- **Secondary:** sign test (share of events where `harx` is better); all 90 sessions, median per-session relative QLIKE
  `harx` vs `har` (low power, reported only); 50/90% coverage of `harx` on event and non-event days.
- **Validity:** the frozen coefficients reproduce E04's last-fold forecasts on a dev replay; the holdout panel passes the
  same integrity checks as the dev panel (hash, symbol set, session count 90).

## Power (from calendar counts and dev effect sizes only)
On dev earnings rows: mean loss reduction 1.17, SD 1.03, `harx` better on 88% of events.

| True effect vs dev | Power, mean test (n = 27) |
|---|---|
| Same as dev | ≈ 1.00 |
| Half | ≈ 0.84 |
| Quarter | ≈ 0.31 |

Sign test at dev effect (critical 20 of 27): ≈ 0.99. The test is well powered unless the earnings effect has shrunk to a
quarter of its dev size.

## Decision
| Outcome | Meaning |
|---|---|
| Success | Independent confirmation: HAR-X's event term is real out of sample. Proceed with F01 using holdout bars as history |
| Fail | The dev finding does not transfer; the risk model choice is reopened before any forward test |
