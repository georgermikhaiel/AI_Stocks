# P0 — Data layer and verification (status: implemented)

## Pipeline
```
data/processed/dev_all_hours.parquet          (io.load_dev: refuses any row on/after 2026-07-10 ET)
  → corporate_actions.adjust_splits            (backward split adjustment to the latest share basis)
  → panel.build_panel(sessions from XNYS calendar)
       dense arrays (S=819 sessions, M=390 slots, A=30 assets); NaN = no bar; early closes masked
  → features.compute_features   → dict of (S, M, A) float32
  → labels.forward_log_return   → (S, M, A) label + entry/exit slots
  → accounting.simulate / stats.* / tracking.record_run
```

## Conventions (all enforced by tests)
| Topic | Rule |
|---|---|
| Bar timestamps | Databento stamps bars by their **start**. Slot *m* = bar starting 09:30+m, known at 09:30+m+1 |
| Decision time | A decision at slot *k* happens at 09:30+k+1 and may use slots 0..k plus earlier sessions |
| Entry/exit | Open of the first observed bar at slot ≥ k+1 (entry) and ≥ k+1+h (exit), each within `tol`=5 slots; `h="close"` exits at the last regular bar's close. Labels never cross sessions |
| Sessions | NYSE calendar from `exchange_calendars`, which is independent of our data. Early closes have 210 slots. Post-close bars on early-close days are dropped |
| Missing bars | NaN price / 0 volume / `observed=False`. Features forward-fill within a session only and expose `staleness`. Labels use the next actual trade, or NaN |
| Splits | `SPLITS` table. Five Dec-2025 sector-ETF splits are data-detected and confirmed by Yahoo split events (2026-12-07) |
| Dividends | Cash, not price adjustment: `data/events/dividends.csv` (380 dev ex-dates, 28 payers; Nasdaq + Yahoo) and `dividends.py` (entitled iff entry_session < ex_session ≤ exit_session; shorts pay). Feed verified unadjusted. `gap`/`prev_session_ret` are still raw on ex-dates |
| Closing price | Our "close" is the 15:59 bar's last trade, not the official closing-auction print |
| Costs | One-way proportional cost on traded dollars, paid from cash. Constant weights therefore re-trade the cost amount |
| Holdout | Only `io.load_holdout`, which requires `data/HOLDOUT_UNLOCK_APPROVAL.txt` containing the user's approval. That file does not exist |

## Features (generic inputs, not indicators)
`ret_{1,5,15,30,60}m`, `ret_since_open`, `gap`, `prev_session_ret`, `rv_{15,60}m` (realised volatility), `relvol_15m` (volume vs. prior-5-session per-minute mean), `staleness`, `minutes_since_open`, `minutes_to_close`.

## Verification methods used
- **Oracle tests:** hand-computed returns, gaps, realised volatility, relative volume, labels, two-period portfolio accounting, Sharpe SE.
- **Property-based (Hypothesis):**
  - *Causality:* randomly perturbing prices, volumes and bar existence after (s, k) leaves all features at (s, ≤k) and earlier sessions bit-identical.
  - *Labels:* labels read strictly after k; perturbing the past leaves them unchanged.
  - *Accounting:* net = gross − cost, and costs ≥ 0 for random portfolios.
- **Metamorphic:** per-asset price rescaling leaves features and labels unchanged; asset permutation permutes outputs; split round-trip; monotone transforms leave rank IC unchanged; the block bootstrap widens for AR(1) data.
- **Fault injection:** missing bars (30% dropped), entry-bar gaps vs. tolerance, duplicates, sub-minute timestamps, DST switch, early close with post-close bars, timezone boundary on the split ex-date, NaN/inf/shape errors.
- **Statistical calibration:** 95% block-bootstrap CI coverage measured by simulation.
- **Integration (real data):** all 819 calendar sessions have data; the gap guard flags *exactly* the 7 known splits before adjustment and none after; coverage matches the independent verification script.
- **Mutation testing (mutmut 2):** results in `docs/experiments/P0_mutation_testing.md`.
