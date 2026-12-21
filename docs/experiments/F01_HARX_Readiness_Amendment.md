# F01 amendment for live HAR-X readiness

**Status: draft for review.** Apply to F01 rev. 3 before freezing if the Claude news lookup is deferred. The holdout remains governed by H01 and requires separate explicit approval. This amendment evaluates next-session variance forecasts on the 30-asset panel.

## Operational checkpoint

Run the pre-open and post-close jobs in shadow mode. Save the frozen HAR and HAR-X forecasts, source snapshots, input manifest, and a verifiable timestamp before 09:30 ET. Keep the existing 09:15 ET forecast cutoff. Refresh earnings dates from company investor-relations announcements and keep the exact information visible at the cutoff. Recompute forecasts independently from the saved inputs. Use the existing realized-variance construction to score the paired forecasts after the close.

At the end of the first earnings season, review pipeline uptime, data availability at the cutoff, missed or incorrect calendar dates, and timestamp verification. Keep comparative live losses, coverage, and confidence intervals sealed until the statistical decision. The operational review can permit continued shadow use. A material change to the scoring, calendar or forecast-generation rules requires a new frozen version and a fresh prospective sample.

## Fixed endpoint and primary comparison

- Start with the first scheduled exchange session after the reviewed protocol and code are frozen and the shadow pipeline is ready. Freeze the universe, model coefficients, realized-variance definition, session calendar, eligibility and missing-data rules, and the ex-post audit method. Use the existing frozen per-asset HAR and pooled HAR-X on identical inputs and rows.
- Conduct a single analysis at the 35th distinct eligible earnings session or after 252 scheduled exchange sessions from launch, whichever comes first. If the cap arrives with fewer than 35 eligible earnings sessions, report insufficient evidence. Include outages in the 252-session clock. Before launch, use only development data to stress-test this sample size with clustered earnings and timing or feed losses. The candidate minimum and cap must be locked before any live scoring.
- An earnings row qualifies if its ticker-session was flagged in the archived forecast-time calendar or is identified as an actual scheduled earnings session under the frozen ex-post audit, using contemporaneous company releases or filing evidence and a fixed release-to-session mapping. This keeps misses and false positives in scope. Freeze the source hierarchy and rules for cancellations and ambiguous times, and complete the audit without looking at paired losses. Use ex-post evidence for labels and audit only. Always score the forecasts exactly as logged.
- For each eligible earnings session, average the paired QLIKE difference HAR minus HAR-X over eligible earnings rows. The primary statistic is the mean of those session averages. Form a two-sided 95% percentile interval with the existing stationary bootstrap on the full trading-session timeline, including non-event days, with mean block length 5, 10,000 valid draws and seed 20261220. In each draw, take the sum of the sampled earnings-session differences divided by the sampled earnings-session count. Apply the frozen paired-row mask, and redraw a replicate containing zero eligible earnings sessions. Report sensitivity to block lengths 3 and 10 as descriptive checks.
- Target at least 95% coverage of the prespecified rows with valid, paired, independently reproducible and timely forecasts, both overall and in the audited earnings cohort. Log excluded rows and timing violations with reasons. Freeze precise denominator and validity rules before launch so forecast misses cannot disappear from the denominator.

## Decision

| Result | Action |
| --- | --- |
| Timing, coverage, and reproducibility checks pass, the lower bound of the primary interval is above zero, and the panel-wide guardrail passes | Approve HAR-X for next-session point estimates of variance on the tested panel. |
| Primary interval lies wholly below zero, or the panel-wide comparison shows clear degradation beyond the guardrail | Keep HAR as the default and investigate. |
| Sample is short, checks fail, the primary interval spans zero, or the guardrail is unresolved | Keep HAR as the default. Record the result and preregister any new evaluation. |

**Panel-wide guardrail:** On all paired rows, average QLIKE within each session. Use the same bootstrap to calculate an upper one-sided 95% bound for the mean of HAR-X loss minus 1.05 times HAR loss. The bound must be at or below zero. Evidence of degradation beyond the margin requires the one-sided lower bound above zero. The 5% margin is a proposed practical tolerance for review before freezing.

**Forecast ranges:** Report coverage and interval score for development-frozen central 50% and 90% intervals, overall and by earnings status. Inspect clusters of misses. E04 observed 84.4% coverage for the nominal 90% interval on earnings rows. Treat live intervals as experimental until a separate calibration criterion passes. A point-forecast pass gives no approval for position sizing or live trading.

## Planning assumptions and references

The development earnings-session QLIKE gain was 1.269 with SD 1.006 over 85 distinct sessions. At half the development effect, an independent-session two-sided t-test needs about 22 sessions for 80% nominal power. A 1.5 planning allowance for dependence implies about 33 sessions, rounded to 35. This is a sizing reference, and the bootstrap's actual power may differ. About 35 sessions may take most of a trading year at the development evaluation cadence. At 85 earnings sessions in 568 development evaluation sessions, 35 projects to about 234 trading sessions if the live cadence is similar. The first earnings season is an operational checkpoint.

- Project sources: E04 results, F01 rev. 3, H01 rev. 2, and F01_power_inputs.json.
- [Patton (2011), volatility forecast comparisons with imperfect proxies](https://doi.org/10.1016/j.jeconom.2010.03.034).
- [Politis and Romano (1994), the stationary bootstrap](https://doi.org/10.1080/01621459.1994.10476870).
- [Christoffersen (1998), interval forecast evaluation](https://doi.org/10.2307/2527341).
