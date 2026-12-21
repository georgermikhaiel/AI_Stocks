# F01 — Forward test of the HAR-X risk model, with a Claude event lookup (DRAFT PLAN, rev. 3)

Status: **DRAFT.** Nothing bought, no account created, no API called, holdout prices not loaded. Revisions 2–3 address
two rounds of independent quant review and a literature check (2026-12-20; findings and fixes logged at the end). Decisions that
need the owner are marked **[OWNER]**. A one-shot holdout check is proposed separately (`H01_holdout_check_proposal_DRAFT.md`).

## 1. Objective

**Does the project's risk model forecast next-session volatility well on data it has never seen, and does a Claude
lookup of unscheduled events make those forecasts better than a simple mechanical news rule?**

This tests **volatility forecasting**, **not trading profitability**: no positions, returns or Sharpe ratios.

### Where E01–E04 leave the project
| Step | Question | Answer |
|---|---|---|
| E00–E02 | Predict which of 30 assets outperforms, net of costs? | **No.** One intraday signal is real but 4–100× too small to trade; no daily signal. Closed. |
| E03 | Learned model vs HAR for volatility? | Ridge +6.8% on a typical day, **almost all from knowing earnings dates.** |
| E04 | Still better once HAR gets the event calendar? | **No** (+1.2%, n.s.). HAR + four event flags ("HAR-X") is the risk model. |

Learning has not beaten a well-specified simple model here; information about upcoming events has. HAR-X covers
scheduled events. The open question is unscheduled ones, which can only be tested forward (the model's knowledge
cutoff is June 2026, and any lookup for a past date would see later information).

**Important caveat inherited from E03/E04:** their earnings flags came from SEC 8-K filing times, which are filed *after*
the decision (100% of the 210 dev events were filed after the prior close). E03/E04 therefore assumed a published
calendar that matches the filings exactly: realistic for large caps, which pre-announce dates, but a hindsight proxy.
F01 Phase 1 must use a genuinely pre-announced calendar (§2).

## 2. Design

### Phases
- **Phase 0 — HAR-X alone on unseen bars (no Claude).** Sessions from 2026-11-16. Frozen coefficients fitted once on all
  development data (`F01_harx_coefficients.json`; the same code reproduces E04's fold forecasts exactly). Uses the
  **hindsight** 8-K calendar, so it is labelled as an upper bound on calendar quality. History for the first 22 sessions:
  see §6 ordering.
- **Phase 1 — live.** All forecasts, calendar snapshots and lookups are stored before 09:15 ET and committed before
  09:30 ET; scored after the close.

### Earnings calendar for live use **[OWNER: source]**
Each earnings date enters only through a **snapshot taken before the decision**, stored with its retrieval time and
source URL. Candidate sources: (a) company investor-relations date announcements, compiled by script or by hand weekly
for the 15 stocks (free); (b) a commercial earnings-calendar feed (licence and cost to be checked). The 8-K filing is used
only afterwards, to verify the snapshot. The 8-K selection rule of `build_earnings_table.py` is not causal (it uses a
company's filings across the whole sample) and is never used live.

### Models (all live, identical rows)
- `harx`: frozen HAR-X, inputs as of the previous close, calendar snapshot as of the previous close.
- `harx_pre` (**mechanical pre-open baseline**): `harx` plus a multiplier for any ticker with an SEC 8-K accepted
  between the prior close and 09:00 ET: item 2.02 → the `calendar_miss` multiplier; items 1.01, 7.01, 8.01 → the
  `material_unscheduled` multiplier (one multiplier per ticker-session, the larger one). Same information window and same
  multipliers as the lookup, no LLM; this separates "Claude" from "fresher information". The double-counting rule below
  applies to `harx_pre` as well.
- `harx_c`: `harx` plus one fixed multiplier per valid Claude flag:
  - `calendar_miss` (a scheduled results release missing from the snapshot): × exp(1.238) = 3.45, the all-dev
    earnings coefficient (`F01_harx_coefficients.json`, H1);
  - `material_unscheduled` (a specific, sourced event expected to affect the session): × exp(0.403) = 1.50, the all-dev
    FOMC coefficient (same file).
  **Double counting:** for both `harx_c` and `harx_pre`, a trigger is dropped when that ticker already has an earnings
  date in the snapshot for that session, or when it refers to CPI/NFP/FOMC (already in `harx`). Multipliers are frozen before H01 and before any Phase 0 bar is loaded.

## 3. The Claude event lookup

- **When:** one request per session, sent 08:30–09:00 ET (scheduler in America/New_York; this machine is on CST). Hard
  deadline 09:15 ET; late, invalid or refused responses count as "no flags".
- **What is asked:** fixed system prompt; user message with the date, the 30 tickers and the events already known:
  *"For each ticker, is there a specific event, published before now, expected to affect trading during today's regular
  session (09:30–16:00 ET)? Report only events with a source URL and publication time. Do not predict price direction."*
  Output in a fixed JSON schema `{ticker, category, description, source_url, published_at, confidence}`; anything not
  matching the schema, without a URL, or with `published_at` after the request is discarded.
- **Model and tools (pinned):** `claude-opus-5-5` **[OWNER: model]**, adaptive thinking, effort `medium`, web search tool
  `web_search_20260318`, `max_uses` 10, `allowed_domains` fixed at freeze **[OWNER]**. Server-side refusal fallback on.
  A change of model or tool version ends the test (a restart is a new trial). Claude API, billed separately from a Claude
  subscription.
- **Reproducibility:** the same request can return different flags; results describe the system as run. Optional
  duplicate request on 10% of sessions to measure flag stability **[OWNER: +10% cost]**.

**Cost (prices verified 2026-12-20; token counts are estimates, to be replaced by `count_tokens` measurements on the real
prompt before freezing).** Search fee $10 per 1,000 searches; search results billed as input tokens.

| Model | $/M in / out | Typical session (50k in, 4k out, 10 searches) | Month (21 sessions) | Worst-case month (100k in, 8k out) |
|---|---|---|---|---|
| Opus 5.5 | 4 / 20 | $0.38 | **≈ $8** | ≈ $14 |
| Sonnet 5.5 | 2 / 10 | $0.24 | ≈ $5 | ≈ $8 |
| Haiku 5.5 | 0.10 / 0.50 | $0.11 | ≈ $2.4 | ≈ $2.4 |

**Audit trail:** append-only `forward/lookups/YYYY-MM.jsonl` (request body and SHA-256, model and tool versions, send and
receive times, `response.id`, request id, full raw response incl. search URLs, parsed flags, validation result); calendar
snapshots in `forward/calendar/`; forecasts of all three models in `forward/forecasts/YYYY-MM-DD.json`. Committed before
09:30 ET daily. Local git timestamps can be forged, so **proof of timing needs a push to a remote before 09:30 ET or a
trusted timestamp [OWNER: needs an account]**.

## 4. Scoring, power, checks, stopping

**Primary test (one test, no multiplicity): `harx_c` vs `harx_pre`.** Statistic: the total QLIKE difference
`Σ [L(harx_pre) − L(harx_c)]` over all scored rows (rows where the two forecasts are identical contribute zero), as a
per-session series; session block bootstrap (mean block 5, 2,000 resamples), 95% CI and two-sided centred p-value.
**Success:** CI excludes 0 in favour of `harx_c`. Each row that either model adjusts gets one category label (union of
both triggers; the larger multiplier's category). Per-category totals and the average difference per flag are reported
descriptively only.

**Secondary:** `harx_c` vs `harx`; `harx_pre` vs `harx`; Phase 0 HAR-X vs plain HAR and vs dev-period level; 50/90%
coverage (overall, event days); risk-targeting RMSE; per category: flag count, the distribution of the realised per-flag
QLIKE gain (the same quantity the power model uses; no separate "hit" definition), false-positive cost, share with a
verifiable source; median per-session relative QLIKE (consistent with
E03/E04) and trimmed means, because mean QLIKE is heavy-tailed.

**Power (recorded in `F01_power_inputs.json`).** The fixed multipliers cap the gain per flag. Model: a correct flag
means the true variance ratio equals the multiplier; realised noise from dev data; flags needed for 80% power at 5%
(single primary test), inflated by an assumed design effect of 1.5 for flags clustered on the same session:

| Category | Gain if correct | Cost if wrong | Break-even share correct | Flags needed at 50% / 60% / 80% correct |
|---|---|---|---|---|
| `calendar_miss` (× 3.45) | +1.33 | −0.49 | 27% | 175 / 93 / 40 |
| `material_unscheduled` (× 1.50) | +0.12 | −0.06 | 32% | 1,301 / 567 / 212 |

With a live calendar, `calendar_miss` should be rare, so the test's power rests mostly on `material_unscheduled`, which
needs hundreds to over a thousand flags: **likely more than a year unless Claude flags several events a day.**
**[OWNER: (a) pilot then confirm, (b) confirmatory up to 12 months accepting low power, (c) drop the Claude lookup and
forward-test HAR-X and `harx_pre` only.]**

**Pilot rule (fixed now, if option (a) is chosen):** a 3-month pilot measures flag frequency only. Confirmatory length =
(flags needed at 60% correct, from the table above, with the pilot's measured design effect replacing 1.5) ÷ (pilot
flags per session), capped at 12 months. Pilot sessions are excluded from the confirmatory test. No pilot loss or gain
figure may change the length, multipliers or prompt.

**Validity checks (run invalid unless all pass):**
1. **Timing (the main control):** every scored lookup received before 09:15 ET and pushed/timestamped before 09:30 ET.
2. **Source dates:** every flag's `published_at` precedes the request (largely automatic live; page ages are unreliable).
3. **Pipeline:** the frozen coefficients reproduce E04's fold forecasts (already true) and Phase 1 forecasts match an
   independent recomputation from stored inputs.
4. **Timing placebos (E04 form):** each Claude flag moved to the previous session, to the next session, and to a
   wrong ticker (same session, same sector) must each keep **at most half** of the real flags' total gain over
   `harx_pre`. Evaluated only if the primary gain is positive.

**Stopping:** one interim look at 50 flags (pooled over categories), for harm only (stop if the primary statistic is
worse for `harx_c` at one-sided p < 0.01);
otherwise stop at the pre-set length. Also stop on spend above the cap, a data outage over 5 sessions, or a model/tool
version change.

**Decision:** success → `harx_c` is the live risk model; no gain → keep `harx` (or `harx_pre` if it beats `harx`), drop
the lookup, write up; harm → drop the lookup.

## 5. Market data after 2026-11-13

HAR-X needs **1-minute bars** (5-minute realised volatility); daily bars cannot compute it.

| Source | Cost | Notes |
|---|---|---|
| **Databento EQUS.MINI `ohlcv-1m`** (current feed) | Usage-based, per GB of uncompressed binary, no monthly fee; EQUS.MINI rate only in Databento's catalog → **exact quote via script**. Volume ≈ 0.7 MB/session, ≈ 15 MB/month | Recommended: identical feed, no recalibration |
| Databento `ohlcv-1d` | — | Unusable (no realised volatility) |
| Free IEX-only 1-minute feeds (e.g. Alpaca free plan) | $0 | Licence **not checked**; IEX-only, latest 15 minutes excluded from history; noisier, different RV → recalibration needed. Not recommended. Full-SIP plan $99/month |
| Yahoo Finance and similar | — | Excluded: terms appear to prohibit automated access outside its APIs (not independently confirmed); provenance unsuitable |

Exact quote (free, nothing downloaded; run yourself, key never pasted into chat):
`! DATABENTO_API_KEY=... .venv/bin/python scripts/forward/databento_cost_quote.py`. The endpoint's URL and auth form are
unconfirmed until it runs once. **Remaining credit:** databento.com/portal/billing; credits apply automatically, are
shared across a team, and expire 6 months after issue.

## 6. Order of steps (holdout protection)

1. Freeze F01 (multipliers, domains, lengths, calendar source) **before** H01 and before any bar after 2026-11-16 is loaded.
2. H01, if approved, runs next, with its own frozen plan.
3. Phase 0 history: using holdout bars as HAR inputs is allowed once H01 has run (whatever its result), or if the owner
   gives up H01. If H01 fails, F01 is paused for redesign before Phase 1 (H01's decision table). Without holdout history,
   Phase 0 scoring starts 22 sessions after 2026-11-16: as of 2026-12-18 that leaves about 2 scorable sessions, so Phase 0
   would mostly run alongside Phase 1.

## 7. Approvals needed

See the decision list given to the owner with this revision (direction; H01; Databento purchase; calendar source;
Claude API account, model and spend cap; pilot vs confirmatory length; remote/timestamp for audit; optional duplicate
requests; daily jobs on this machine).

## 8. Review log (rev. 2)
Quant review: B1 live calendar not causal → §2 snapshot calendar, Phase 0 labelled hindsight; B2 Claude vs fresher
information → `harx_pre` baseline, primary vs `harx_pre`; B3 power capped by multipliers → per-category power table and
pilot option; S1 redundant success condition → replaced, ratio statistic defined; S2 placebo could not fail → timing and
wrong-ticker placebos; S3 coefficients → all-dev fit recorded, reproduction check; S5/S6 → holdout calendar and power
inputs scripted and committed; S7 → §6; S8, S9 → owner items, tool version pinned, NY-time scheduling; M1 cost table
corrected; M2 double counting rule; M3/M4/M5 wording and robust secondaries. Literature check: prices and search fee
confirmed; Databento billing basis and balance location added; Yahoo/Alpaca wording softened; references below.
S4 (H01 clustering) → H01 rev. 2 uses a per-session t-test; power 0.99 / 0.62 / 0.21.

Quant review round 2 (rev. 3): N1 `harx_pre` vs `harx_c` multiplier mismatch on item 2.02 → same mapping; N2 `harx_pre`
double counting → same rule; N3 per-category ratio undefined → single primary on the total difference, categories
descriptive; N4 Holm/power mismatch and clustering → single test, design effect 1.5; N5 two "hit" definitions → one
(per-flag gain); N6 placebos could fail a valid system → E04 "at most half the gain" form; N7 multipliers not from the
frozen file → exp(1.238), exp(0.403), and a check that the JSON numbers reproduce the fit; N8 pilot forking paths →
fixed rule, frequency only, pilot excluded; N9 H01/F01 history conflict → §6 aligned; N11 interim pooled; N12 Phase 0
length stated.

## References (checked 2026-12-20)
Corsi (2009) *J. Financial Econometrics* 7(2), 174–196 · Patton (2011) "Volatility forecast comparison using imperfect
volatility proxies", *J. Econometrics* 160(1), 246–256 · Liu, Patton & Sheppard (2015), *J. Econometrics* 187(1), 293–311 ·
Duan (1983) *JASA* 78, smearing (not verified by the check) · earnings-announcement volatility: no external reference
verified; the plan relies on the project's own estimate · Anthropic pricing: platform.claude.com · Databento:
databento.com/docs.
