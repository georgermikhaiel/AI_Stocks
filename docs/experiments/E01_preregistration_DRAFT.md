# E01 — Signal existence and economics (DRAFT pre-registration)

Status: DRAFT. Becomes binding when committed with status FROZEN, before any E01 model output is examined.

- Question / hypotheses / models / inputs / targets / success & failure: see docs/01_initial_research_report.md §8.
- Data: data/processed/dev_all_hours.parquet only, split-adjusted per corporate-actions table (P0).
- Evaluation: expanding walk-forward, first 250 sessions train, monthly test blocks, purge = horizon, embargo = 1 session.
  Decisions at bar close +1 min (bar-start timestamps). Non-overlapping evaluation grid per horizon.
- Horizons: 15, 30, 60, 120 min, to-close. Targets: raw and SPY-beta-residual log return.
- Models: zero; reversal (−r_15m); momentum (+r_since_open); ridge (alpha grid {1e-2..1e3}, 6 values); LightGBM
  (num_leaves {15,31}, learning_rate {0.03}, min_data_in_leaf {500,2000}, early stopping on inner validation).
- Primary metric: mean per-timestamp cross-sectional Spearman rank IC; 95% CI by stationary block bootstrap over sessions
  (mean block 10 sessions, 2000 reps). Holm correction over (horizon × target × model) for the H1 decision.
- Secondary: OOS R² vs zero, break-even round-trip cost of a top-minus-bottom-tercile dollar-neutral portfolio, turnover.
- Seeds: 0,1,2 (LightGBM); report mean and spread.
- Every evaluated configuration appended to TRIALS.csv.

## Added 2026-12-05 (user request): buy / hold / sell classifier arm
- Label: triple-barrier class per (asset, decision time): +1 if the forward path hits +b before -b within the horizon,
  -1 if it hits -b first, 0 (hold) otherwise. b = max(2 x round-trip cost, 0.5 x trailing 60-min realised vol x sqrt(h)), fixed in advance.
- Model: LightGBM multiclass with the same inputs and grid as the regression arm.
- Decision: buy if P(+1) - P(-1) > threshold, sell if < -threshold, else hold. Threshold chosen on inner validation only.
- Compared with the regression arm on the SAME decision grid and costs: net P&L, break-even cost, rank IC of P(+1)-P(-1).
- Question answered: does framing the problem as classification (what a "fast intuitive" day-trader model would do) beat
  predict-the-return-then-decide, at equal information?
