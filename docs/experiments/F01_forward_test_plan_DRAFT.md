# F01 — Forward test of the HAR-X risk model, with a Claude event lookup (DRAFT PLAN)

Status: **DRAFT.** Nothing has been bought, no account created, no API called, holdout not loaded. Every cost below
needs the owner's approval (checklist at the end). A one-shot holdout check is proposed separately in
`H01_holdout_check_proposal_DRAFT.md`.

## 1. Objective

**Does the project's risk model forecast tomorrow's volatility well on data it has never seen, and does a Claude lookup
of unscheduled events make those forecasts better?**

This tests **volatility forecasting** (how much an asset will move), **not trading profitability**. No positions, no
returns, no Sharpe ratios are claimed. A good risk model is useful for sizing positions and for knowing when the system
lacks information; it does not say which way prices will go.

### Where E01–E04 leave the project (for the owner to confirm the direction)

| Step | Question | Answer |
|---|---|---|
| E00–E02 | Can models predict *which* of 30 assets will outperform, net of costs? | **No.** One intraday signal is real but 4–100× too small to trade; no daily signal detected. Direction prediction closed. |
| E03 | Can a learned model forecast volatility better than the standard HAR model? | Yes at next-day horizon (+6.8% typical day), **but almost all of it came from knowing earnings dates.** |
| E04 | Does the learned model still win once HAR is also told the event calendar? | **No** (+1.2%, not significant). HAR plus four event flags ("HAR-X") is the risk model. |

Learning has not beaten a well-specified simple model on these 30 assets. What clearly helps is *information about
upcoming events*. HAR-X knows scheduled events (earnings, CPI/jobs, Fed, early closes); its blind spot is
**unscheduled** ones (guidance changes, regulatory decisions, deals, legal rulings, product or safety news). That is the
gap the Claude lookup is meant to fill, and it can only be tested going forward, because Claude's training covers
2023–2026 and a lookup for a past date would leak hindsight.

**If this is not the direction you want,** the alternatives are a write-up and stop, or buying broader data (more
assets, which is the main lever on statistical power).

## 2. Design

### Phases
- **Phase 0 — HAR-X alone on unseen data (no Claude).** Sessions from 2026-11-16 (first session after the holdout) to the
  freeze date. These bars have never been loaded, so HAR-X with **coefficients frozen from the development fit**
  (E04, all dev data) is a genuine out-of-sample check. HAR inputs need 22 prior sessions: either use the holdout bars as
  history only (allowed only if the H01 check is run first, or the owner explicitly accepts it) or start scoring 22
  sessions after 2026-11-16.
- **Phase 1 — live.** From the freeze date: each session, HAR-X forecast and Claude lookup are made and stored **before
  09:15 ET**, then scored after the close.

### Models compared (both live, same rows)
- `harx`: frozen pooled HAR-X; inputs as of the previous close. Event calendar for the coming session: earnings
  (`build_earnings_table.py` rule, refreshed weekly from SEC; XOM under **both** CIKs 34088 and 2115436), CPI/NFP, FOMC,
  early closes.
- `harx_c`: identical, plus one fixed adjustment per Claude flag (no fitting on forward data):
  - `calendar_miss` (a scheduled results release the calendar lacks): multiply the variance forecast by
    exp(1.23), the dev earnings coefficient;
  - `material_unscheduled` (a specific, sourced event expected to affect that session): multiply by exp(0.48), the dev
    FOMC coefficient.
  The multipliers are fixed before freezing (owner may change them then, not after).

## 3. The Claude event lookup

**When.** One request per session, sent between 07:30 and 09:00 ET on the session day; hard deadline 09:15 ET. A response
received after the deadline, or failing validation, counts as "no flags" (the forecast falls back to `harx`). This is
strictly before the 09:30 open, so nothing that happens during the session can enter. Note: the lookup can see overnight
and pre-market news that `harx` (decision at the previous close) does not; that extra information is the point being
tested.

**What is asked.** System prompt fixed at freeze. User message: the date, the 30 tickers, the calendar events already
known (so they are not re-reported), and the question: *"For each ticker, is there a specific event, published before
now, that is expected to affect trading during today's regular session (09:30–16:00 ET)? Report only events with a
source URL and publication time. Do not predict price direction."* Answer format fixed by a JSON schema:
`{ticker, category: calendar_miss | material_unscheduled, description, source_url, published_at, confidence}`.
Anything not matching the schema, without a URL, or with `published_at` after the request time is discarded.

**Model and settings.** `claude-opus-5-5` (the default; Sonnet 5.5 or Haiku 5.5 are cheaper options the owner can choose,
costs below), adaptive thinking, effort `medium`. Server web search tool with `max_uses` 10 and an `allowed_domains`
list fixed at freeze (e.g. sec.gov, company press-release wires, major news wires, fda.gov, federalreserve.gov, bls.gov).
Server-side refusal fallback enabled; a refusal counts as "no flags". Run from a script on this machine, Claude API
(billed separately from a Claude subscription).

**Tokens and cost (estimates; verify current prices before approval).** Web-search results are billed as input tokens.

| Per session | Input tokens | Output tokens (incl. thinking) | Searches |
|---|---|---|---|
| Typical | ~50,000 | ~4,000 | ~10 |
| Worst case (cap) | ~100,000 | ~8,000 | 10 |

| Model | Price ($/M in / out) | Typical per session | Per month (21 sessions) | Worst-case month |
|---|---|---|---|---|
| Opus 5.5 | 4 / 20 | ≈ $0.38 | **≈ $8** | ≈ $16 |
| Sonnet 5.5 | 2 / 10 | ≈ $0.24 | ≈ $5 | ≈ $9 |
| Haiku 5.5 | 0.10 / 0.50 | ≈ $0.11 | ≈ $2.5 | ≈ $3 |

Search fees assumed at $10 per 1,000 searches ($0.10 per session), **to be verified** on Anthropic's pricing page.
A hard monthly spend cap is set in the API console before the first call.

**Audit trail.** Append-only `forward/lookups/YYYY-MM.jsonl`, one record per request: request body (and its SHA-256),
model id, local send and receive times (NTP-synced clock), `response.id` and request id, the full raw response including
search result URLs and page ages, the parsed flags, and the validation outcome. The HAR-X and `harx_c` forecasts are
written to `forward/forecasts/YYYY-MM-DD.json` in the same pre-open window. Both files are committed to git before 09:30 ET
each day, and the commit hash is recorded with the next day's run, so any later edit is detectable. Nothing is ever
rewritten; corrections are new records.

## 4. Scoring, decision rule, power, checks, stopping

**Primary test (Claude adds value).** On rows where Claude raised a valid flag, the per-flag QLIKE reduction
`L(harx) − L(harx_c)`. Unflagged rows have identical forecasts and contribute zero. Mean reduction with a session
block bootstrap CI (mean block 5, 2,000 resamples). **Success:** CI excludes 0 in favour of `harx_c`, **and** overall
mean QLIKE over all rows is not worse than `harx` (upper CI end of the relative change < +1%).

**Secondary.** HAR-X out-of-sample: QLIKE vs plain HAR and vs the dev-period level; 50/90% interval coverage overall and
on event days; risk-targeting RMSE. Flags: count per month, share with a verifiable source, share by category,
precision (share of flagged rows whose realised RV is above the HAR-X forecast).

**Power / minimum length.** Effect sizes from E04's dev earnings rows: mean loss reduction 1.17, SD 1.03 per event.
Assuming the same spread, a flag worth 50% of an earnings flag needs ≈ 25 flags (80% power, α = 0.05); a flag worth 25%
needs ≈ 98. Flag frequency is unknown; at 10 / 20 / 40 flags per month that is 2.5–10 / 1.2–5 / 0.6–2.5 months.
**Minimum: 100 valid flags and at least 60 sessions; maximum 12 months.**

**Validity checks (run invalid unless all pass).**
1. Timing: every scored lookup was received before 09:15 ET and committed before 09:30 ET.
2. No leakage: every `published_at` and every search result's page age is before the request time (spot-checked on 20
   random flags by hand each month).
3. Pipeline: Phase 0 HAR-X reproduces E04's `harx` forecasts exactly on a dev-period replay.
4. Placebo: each month, the same adjustment applied to 20 randomly chosen unflagged rows must *not* reduce QLIKE (CI
   includes or is above 0).

**Stopping.** One interim look at 50 flags, for harm only: stop if the flagged-row loss is worse with one-sided
p < 0.01. Otherwise stop at the minimum length when it is reached, or at 12 months. Also stop on: cumulative API spend
above the approved cap, data-feed outage over 5 sessions, or a change to the Claude model or tool versions that the
plan pinned (logged; restart counts as a new trial).

**Decision.**
| Outcome | Next |
|---|---|
| Success | Keep `harx_c` as the live risk model; optional second phase tuning the multipliers on forward data under a new plan |
| No significant gain, no harm | Keep `harx`; Claude lookup not worth its cost for volatility; write up |
| Harm | Drop the lookup; write up |

## 5. Market data after 2026-11-13

HAR-X needs **1-minute bars**: its inputs and target are 5-minute realised volatility. Daily bars (`ohlcv-1d`) cannot
compute it, so they are not an option for this test.

| Source | What | Cost | Notes |
|---|---|---|---|
| **Databento EQUS.MINI `ohlcv-1m`** (current feed) | Same feed, same 30 symbols, history after 2026-11-13 plus a daily pull | **Exact quote needed** (see below). Volume is small: the existing file is ≈ 12,700 bars per session, ≈ 0.7 MB/session as binary, ≈ 15 MB/month, ≈ 0.2 GB/year | Recommended: identical feed, so the frozen model needs no recalibration |
| Databento `ohlcv-1d` | Daily bars | Not usable | Cannot compute realised volatility |
| Free IEX-only 1-minute feeds (e.g. a broker's free market-data tier) | 1-minute bars from one exchange | $0 | **Licence must be checked** for this use. A single-venue feed gives noisier, systematically different RV, so the frozen model would need recalibration; not recommended |
| Yahoo Finance and similar | Scraped bars | — | Excluded: terms of service do not permit this use |

**Getting an exact Databento quote yourself (free, no data downloaded).** Databento's metadata endpoints price a query
before you buy it. With your API key in the environment, run in the Claude Code prompt (the `!` runs it outside the
sandbox; do not paste the key here):

```
! DATABENTO_API_KEY=... .venv/bin/python scripts/forward/databento_cost_quote.py
```

It asks for the cost and billable size of (a) 2026-11-16 → today and (b) one typical month, for the 30 symbols. **Your
remaining credit** is shown when you sign in to the Databento portal, on its billing/usage page (I could not load
Databento's site to confirm the exact menu; their pricing page is JavaScript-only).

## 6. Approvals needed (nothing is done until each is ticked)

- [ ] **Direction**: forward test of HAR-X with the Claude lookup, as above (vs write-up/stop, or broader data).
- [ ] **H01 holdout check**: run it or not (separate proposal; decides whether holdout bars may serve as history).
- [ ] **Databento**: buy EQUS.MINI `ohlcv-1m` from 2026-11-16 onward plus daily pulls. Cost: the exact quote from the
      script (expected to be small at ≈ 15 MB/month).
- [ ] **Claude API**: a Console account or key (`ant auth login`), billed separately from your subscription; model choice
      (Opus 5.5 ≈ $8/month, Sonnet 5.5 ≈ $5, Haiku 5.5 ≈ $2.5); a monthly spend cap (suggest $25).
- [ ] **Fixed choices before freezing**: flag multipliers, allowed search domains, minimum length (100 flags, 60
      sessions), maximum 12 months.
- [ ] **Daily operation**: a scheduled pre-open job on this machine (07:30–09:15 ET) and a post-close data pull; the
      machine must be on, or a cloud schedule approved separately.
