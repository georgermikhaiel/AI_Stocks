# E04 — Does ridge beat HAR once HAR knows the calendar? Results (development data only)

*Run 2026-12-20 at commit `8e712b0` (frozen pre-registration `E04_preregistration.md`; frozen code `c318a06`, no
changes since). No deviations. Holdout not loaded. Raw output: `E04_results.json`; forecasts:
`data/processed/E04_oos_forecasts.npz`. 1 trial logged in `TRIALS.csv` (cumulative 58).*

## Verdict

**Valid run. No significant difference between `ridge` and `harx` at H = 1.** Median per-session relative QLIKE
improvement of ridge over HAR-with-events: **+1.2%** [95% CI −1.1%, +3.2%], p = 0.27, win rate 52%. The pre-registered
decision row is **"Otherwise"**: `harx` becomes the project's risk component, and no neural volatility model is pursued
on this data.

**Not an independent finding.** E03's exploratory check had already shown that ridge's edge over plain HAR nearly vanishes
without earnings days (+1.5% [−0.9, +4.6]). E04 confirms that suggestion under a pre-stated rule on the same development
data. It is a confirmation of something already seen, not new out-of-sample evidence.

## Validity controls (all pass)

| Control | Result | Requirement |
|---|---|---|
| 1. Positive: `harx` beats `har` on earnings rows | mean QLIKE −91.5% [−88.0, −93.9]; CI of the difference excludes 0 | CI excludes 0 |
| 2. Earnings flag one session later | keeps −1.7% of the gain (vs +91.5%) | ≤ half the gain |
| 2b. Earnings flag one session earlier | keeps −2.2% of the gain | ≤ half the gain |
| 3. Reuse integrity | reproduces E03's +0.06799 exactly | equal to 3 decimals |

The gain on earnings days depends on the exact day, in both directions.

## Primary test (H = 1)

| Comparison | Median r | 95% CI | p | Win rate | Result |
|---|---|---|---|---|---|
| ridge vs harx | +1.2% | [−1.1%, +3.2%] | 0.27 | 0.52 | no significant difference |

E04 was powered to detect ≈ 4%; a gain of ridge over HAR-X between 0 and ≈ 4% is not ruled out.

## Secondary results (median per-session relative improvement; mean QLIKE in brackets where informative)

**H = 1**

| Rows | ridge vs harx | harx vs har | harx_asset vs harx |
|---|---|---|---|
| All | +1.2% [−1.1, +3.2] | **+4.2%** [+1.8, +7.5] | +2.2% [−0.1, +4.2] |
| Without earnings rows | +1.3% [−0.9, +3.5] | +0.6% [−1.9, +2.5] | +2.3% [−0.1, +4.2] |
| Earnings rows only | +0.8% [−14.5, +11.0] | **+95.4%** [+93.8, +96.2] | +3.7% [−3.2, +6.1] |
| ETFs | +1.9% [−1.8, +5.7] | +1.2% [−1.4, +5.6] | +0.8% |
| Single stocks | +0.4% [−1.3, +2.8] | +4.4% [+2.4, +8.5] | +1.7% |

Mean QLIKE (crisis-weighted): ridge vs harx +5.4% [+0.7, +9.9]; harx vs har +10.9% [+6.0, +14.7].

**H = 5:** ridge vs harx −7.1% [−14.6, +0.5] (single stocks −8.6% [−17.9, −3.3]: HAR-X better); harx vs har +11.2%
[+4.6, +15.1]. The five-session event counts help at H = 5, where E03's ridge had only next-session flags.

**Event coefficients (log variance, H = 1, five folds):** own earnings +1.20 … +1.26 (variance ≈ 3.4× on an earnings
session); FOMC +0.42 … +0.54; CPI/NFP +0.15 … +0.21; early close −0.53 … −0.73 (shorter session, RV not rescaled).
Stable across folds.

**Calibration (`harx`, central 50% / 90% coverage):** all rows 0.519 / 0.896; earnings rows 0.519 / 0.844 (90% interval
somewhat too narrow on earnings days, 135 rows).

**Risk targeting (`harx`):** RMSE 0.234 over assets, SPY 0.233; E03's ridge 0.235 / 0.238, har 0.244 / 0.248.

## Interpretation

1. **E03's learned-model win was the event calendar.** Once HAR is told about earnings, macro releases, FOMC days and
   early closes, ridge's remaining typical-day advantage is +1.2% and not significant. On days without own earnings,
   neither ridge nor the event dummies add detectably over plain HAR.
2. **A simple, interpretable model is the risk component:** pooled HAR plus four event dummies, with stable, sensible
   coefficients. It is at least as good as ridge for next-day volatility and better for next-week volatility on single
   stocks.
3. **Across E01–E04, learning has not beaten a well-specified simple model** on these 30 assets. The one place where
   extra information clearly helps is scheduled events, and that information is captured by a dummy.
4. **The remaining blind spot is unscheduled events.** HAR-X is well calibrated overall, but it can only anticipate what
   is on the calendar.

## Decision (pre-registered row "Otherwise")

- `harx` is the project's risk component.
- No neural volatility model on this data.
- Remaining choices for the owner: a forward test (including the Claude event-lookup idea for unscheduled events), a
  write-up and stop, or a broader-data purchase.

## Limitation noted after the run (2026-12-20, from the F01 quant review)
The earnings flags in E03 and E04 come from SEC 8-K filing times, and every one of the 210 development events was filed
after the prior close, i.e. after the decision. The flags therefore assume a published earnings calendar that matches
the filings exactly. Large caps pre-announce their dates, so this is realistic, but it is a hindsight proxy, and the
selection rule (company median day-of-quarter) uses the whole sample. Any live use must take dates from snapshots of
pre-announced calendars (see F01). No E03/E04 number changes.
