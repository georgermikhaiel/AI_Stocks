# HANDOFF — AI Stocks Research

Last updated: 2026-12-20 (commit after `1553c9c`). Read this first, then `docs/research_log.md`.

## Where the project stands
| Step | Question | Result |
|---|---|---|
| E00–E02 | Predict which of 30 assets outperforms, net of costs? | **No.** Direction research closed (`docs/04_direction_research_closeout.md`). |
| E03 | Learned models vs HAR for next-day/next-week volatility? | Ridge +6.8% (H=1, significant), **almost all from knowing earnings dates.** |
| E04 | Ridge vs HAR + event dummies ("HAR-X")? | **No difference** (+1.2%, p 0.27). HAR-X is the project's risk model. No neural model on this data. |
| F01 | Forward test of HAR-X, plus a Claude lookup of unscheduled events | **Draft rev. 3**, reviewed twice. Waiting on owner decisions. |
| H01 | One-shot holdout check: HAR-X beats HAR on earnings days | **Proposal draft.** Waiting on owner decision. |

All experiments ran on development data only (2023-04-03 … 2026-07-09). The holdout (2026-07-10 … 2026-11-13,
`data/holdout_locked/`) has **never been loaded**. Only its SEC earnings *dates* were read.

## Open decisions (owner)
1. **Direction:** forward test (recommended), write-up and stop, or buy broader data.
2. **Claude lookup:** (a) 3-month pilot measuring flag frequency, then a confirmatory test sized by the rule fixed in F01
   §4 (recommended, ≈ $25); (b) 12 months, accepting low power; (c) drop it.
3. **H01:** run after F01 is frozen (recommended). Spends the holdout. Power 0.99 / 0.62 at the full / half dev effect.
4. **Databento:** owner runs `! DATABENTO_API_KEY=... .venv/bin/python scripts/forward/databento_cost_quote.py` (free
   quote), then approves a cost. About 15 MB/month. Credit balance: databento.com/portal/billing (credits expire after 6 months).
5. **Live earnings calendar:** company investor-relations announcements, snapshotted weekly (recommended, free), or a paid feed.
6. **Claude API:** Console account (billed separately from the Claude subscription). Opus 5.5, $25/month cap
   (recommended, ≈ $8 expected). Optional duplicate requests on 10% of sessions (≈ +$1/month).
7. **Proof of timing:** push the daily log to a private GitHub repo before 09:30 ET (recommended; needs an account).
8. **Daily jobs on this Mac** before the open and after the close (the Mac must be awake).

Nothing has been bought, no account created, no Claude API call made.

## Next steps once decided
1. Write the allowed search domains and finalise F01 with the choices above. Re-run both reviewers on it, then freeze F01.
2. Run H01 if approved: write its frozen pre-registration, load the holdout once, report whatever it shows.
3. Build the forward pipeline: data pull, calendar snapshots, the `harx`, `harx_pre` and `harx_c` forecasts, the lookup
   client, JSONL audit log, push before 09:30 ET, and post-close scoring.

## Working rules (from the owner)
- **Before any decision request:** the quant-reviewer critiques the plan or result and the literature-verifier checks
  outside claims. Fix what doesn't need the owner, then give a decisions-only list (recommendation, reviewers' view if it
  differs, cost). Stop only for money, accounts, the holdout, trading integrations or a change of direction.
  - The agent definitions are in `.claude/agents/`. They didn't load in the 2026-12-20 session, so they ran as
    general-purpose agents with the same instructions. A restart should register them.
- Pre-registration discipline: draft → reviewed → frozen (FROZEN status + commit recorded) → one real run at the frozen
  code → results written up whatever they show, and every trial logged in `docs/experiments/TRIALS.csv` (58 so far).
- Never load `data/holdout_locked/` or call `aistocks.io.load_holdout` without explicit approval.
- SEC requests use the User-Agent `AIStocksResearch maskethemaskboi@gmail.com`; the owner authorised that dummy address
  for this purpose only.
- Never paste API keys into chat; scripts read them from the environment and the owner runs them with `!`.
- Settings files are write-protected for Claude. The sandbox allowlist (`data.sec.gov`, `www.sec.gov`) is set by the owner.

## How to run
- Python: `PYTHONPATH=src .venv/bin/python …` (no `python`/`uv` on PATH). Tests: `PYTHONPATH=src .venv/bin/python -m pytest -q` (148 pass).
- E03/E04: `scripts/run_e03.py`, `scripts/run_e04.py` (`--smoke` = shuffled-target check; E03 also has `--power`).
- Earnings (dev): `scripts/corporate_actions/fetch_earnings_sec.py` → `build_earnings_table.py` → `data/events/earnings.csv`.
- Forward inputs: `scripts/forward/freeze_harx_coefficients.py` (all-dev HAR-X fit; reproduces E04 exactly),
  `power_inputs.py`, `build_holdout_calendar.py` (dates only).

## Key files
- Plans: `docs/experiments/F01_forward_test_plan_DRAFT.md`, `H01_holdout_check_proposal_DRAFT.md`
- Results: `docs/experiments/E03_results.md`, `E04_results.md` (+ `.json`), and frozen pre-registrations alongside them
- Frozen model: `docs/experiments/F01_harx_coefficients.json` (H=1: earnings +1.238, FOMC +0.403, CPI/NFP +0.138,
  early close −0.732 log variance)
- Power: `docs/experiments/F01_power_inputs.json`

## Known caveats
- E03/E04's earnings flags come from SEC 8-K filing times, filed *after* the decision. That's a hindsight proxy for a
  published calendar, noted in `E04_results.md`. Live use needs pre-announced date snapshots.
- QLIKE differences are heavy-tailed (a few crash days dominate the mean), hence median-based primary tests.
- Power is the binding limit throughout: few independent observations across 30 correlated assets.
