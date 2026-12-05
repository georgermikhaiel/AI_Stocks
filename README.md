# AI Stocks Research (Claude)

Research project: can a learned cross-asset model extract out-of-sample, cost-surviving value from US equity market data?
Start with `docs/01_initial_research_report.md`.

## Layout
- `data/raw/` – Databento EQUS.MINI OHLCV-1m (not in git; licensed for internal use)
- `data/processed/dev_all_hours.parquet` – development period (819 sessions, 2023-04-03 .. 2026-07-09)
- `data/holdout_locked/` – **protected holdout** (final 90 sessions, 2026-07-10 .. 2026-11-13). Do not load without explicit approval.
- `scripts/verify_and_split.py` – hash check, integrity checks, holdout split → `data/dataset_report.json`
- `scripts/horizon_cost_diagnostic.py` – E00 descriptive diagnostic (dev only)
- `docs/research_log.md` – chronological log, including failures
- `docs/experiments/` – pre-registrations, results, `TRIALS.csv` (every evaluated configuration)

## Setup
```
python3 -m venv .venv && .venv/bin/pip install polars pyarrow zstandard pandas numpy
.venv/bin/python scripts/verify_and_split.py
```
