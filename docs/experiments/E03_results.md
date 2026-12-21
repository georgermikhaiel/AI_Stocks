# E03 — Volatility forecasting: results (development data only)

*Run 2026-12-20 at frozen commit `e191b83` (`E03_preregistration.md`); code unchanged since the freeze; no deviations.
Holdout (2026-07-10 …) not loaded. Raw output: `E03_results.json`; per-row forecasts:
`data/processed/E03_oos_forecasts.npz`. 17 trials logged in `TRIALS.csv` (cumulative 57).*

## Verdict

**Valid run. The pre-registered criterion is met once: `ridge` beats per-asset HAR at H = 1** (next-session volatility),
median per-session QLIKE improvement **+6.8%** [95% CI +3.0%, +9.4%], Holm p = 0.002, win rate 59% of sessions. That clears
the 3% materiality bar. The other three primary tests show no significant difference.

**Caveat that changes what this means (exploratory, below):** almost all of the gain comes from earnings days. With each
stock's own earnings-session rows removed, ridge's median gain at H = 1 falls to +1.5% [−0.9%, +4.6%], not distinguishable
from zero. The learned model wins mainly because it is told when earnings are due, and HAR, as pre-registered, is not.

## Validity controls (all pass)

| Control | Result | Requirement |
|---|---|---|
| Positive: `har` beats `rw` (H = 1) | mean QLIKE 22% better, CI excludes 0 | CI excludes 0 |
| Planted signal | +62.6% vs `har` | > 30% |
| Canary `ridge` vs constant | CI upper end ≥ 0 | ≥ 0 |
| Canary `hgb` vs constant | CI upper end ≥ 0 | ≥ 0 |
| Shift (one-session look-ahead) | +100% (an exact identity at H = 1) | > 20% |

## Primary tests (median per-session relative QLIKE improvement over `har`)

| Model | H | Median | 95% CI | Win rate | Holm p | Result |
|---|---|---|---|---|---|---|
| ridge | 1 | **+6.8%** | [+3.0%, +9.4%] | 0.59 | **0.002** | **beats HAR (material)** |
| hgb | 1 | +0.9% | [−1.4%, +4.1%] | 0.51 | 0.51 | no significant difference |
| ridge | 5 | +2.8% | [−1.3%, +6.6%] | 0.55 | 0.42 | no significant difference |
| hgb | 5 | −5.5% | [−12.3%, +1.1%] | 0.44 | 0.37 | no significant difference |

E03 was powered to detect ≈ 9% (H = 1) and ≈ 13% (H = 5); the three nulls do not rule out smaller gains.

## Secondary results

**Mean QLIKE ("crisis-day" statistic), relative to `har`:** ridge +15.7% [+9.4, +21.2] (H = 1) and +7.3% [+1.0, +10.6]
(H = 5); hgb +5.7% [+1.3, +9.5] (H = 1) and −11.9% [−17.1, −1.1] (H = 5, worse than HAR). As planned, these rest on a few
shock days and are not evidence about typical days.

**Attribution (mean QLIKE):** pooling alone (`har_pooled` vs `har`) +1.8% [−4.2, +8.0] at H = 1; the extra inputs
(`ridge` vs `har_pooled`) +14.1% [+9.9, +18.3]. At H = 1 the gain is the inputs, not pooling.

**Segments (mean QLIKE, ridge vs har, H = 1):** event-next rows +85% [+81, +89]; no-event rows +6.8% [−0.0, +13.7];
ETFs +13.7%, single stocks +17.6%, top decile of `rw` forecast +13.9%.

**Calibration (central 50% / 90% interval coverage, nominal 0.50 / 0.90):** all models within about 1–4 points overall
(HAR 0.513 / 0.894, ridge 0.512 / 0.895). On event days HAR under-covers (0.488 / 0.853: it misses the jump); ridge does
not (0.542 / 0.898).

**Risk targeting (RMSE of log realised / target volatility over months, 10% target):** ridge 0.235, `har_pooled` 0.236,
`rw` 0.237, `hgb` 0.237, `har` 0.244, `ewma` 0.289. SPY alone: 0.235–0.248 for all but ewma (0.349). Differences between
the better models are small.

## Exploratory (not pre-registered; computed from the saved forecasts, no refitting)

Median per-session relative QLIKE improvement over `har`, restricting the rows that enter each session's loss:

| Rows used | ridge H = 1 | hgb H = 1 | ridge H = 5 | hgb H = 5 |
|---|---|---|---|---|
| All (primary) | +6.8% [+3.0, +9.4] | +0.9% | +2.8% | −5.5% |
| Without own-earnings rows (135 of ≈ 17,000) | +1.5% [−0.9, +4.6] | −1.4% | +1.1% | −5.2% |
| Also without CPI/NFP/FOMC sessions | +1.2% [−1.1, +4.3] | −1.6% | +0.8% | −5.4% |

Only about 1% of rows fall on earnings days, but they touch many sessions and the loss differences there are large:
HAR cannot anticipate a scheduled jump in volatility, while ridge, given the earnings date, can.

## Interpretation

1. **The pre-registered answer is "yes, at H = 1".** A pooled ridge model with cross-asset and calendar inputs forecasts
   next-session volatility materially better than per-asset HAR on the typical session.
2. **What it learned is mostly the earnings calendar.** That is real and useful (scheduled events are known in advance),
   but it is not evidence that *learning* adds much: a HAR with one earnings dummy would very likely capture most of it.
   On ordinary days the learned models add at most a few percent, which E03 cannot detect.
3. **Gradient-boosted trees did not help**, and at H = 5 they look worse than HAR on several secondary measures.
4. **Calibration is good across the board**; the one systematic miss is HAR on event days, which an event input fixes.

## Decision

The pre-registered decision table says: the learned forecaster (`ridge`, H = 1) becomes the project's risk component, and
the next step is one small cross-asset neural volatility model against it.

Recommended amendment for the owner: before any neural model, run a short pre-registered check of **HAR with an
earnings (and macro) dummy** against `ridge`. If HAR-X matches ridge, the simple model is the risk component and the
neural step has little room to add value on this data; if ridge still wins on non-event days, the neural step is justified.

## Errata to the frozen pre-registration's references (added 2026-12-20; protocol unaffected)
A literature check found: Patton (2011) is "Volatility forecast comparison using imperfect volatility proxies", pp.
246–256; Liu, Patton & Sheppard (2015) is subtitled "A comparison of realized measures across multiple asset classes",
pp. 293–311; Duan (1983) could not be verified by the check (to confirm); Moreira & Muir (2017) is contested — a 2020
*J. Financial Economics* study found volatility-managed portfolios do not systematically beat unmanaged ones out of
sample. E03 used Moreira & Muir only to explain why volatility-timed returns were *not* tested, so no result changes.
