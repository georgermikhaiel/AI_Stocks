# Research log

## 2026-12-05 — Project start
- Verified the Databento file (SHA-256 matches manifest). 11,502,572 rows, 10,408,704 regular-session rows, 30 symbols, 909 sessions (2023-04-03 .. 2026-11-13).
- Holdout physically split: 2026-07-10 .. 2026-11-13 (90 sessions). Only counts/calendar facts were inspected.
- Bug found and fixed in my own verification script: polars `dt.hour()` returns Int8, so `hour*60` overflowed and no regular-session minutes were detected on the first run. Cast to Int32. (Exactly the kind of bug the planned oracle tests must catch.)
- Found: prices are NOT split-adjusted (NVDA 2024-06-10 10:1, WMT 2024-02-26 3:1, XLB/XLE/XLK/XLU/XLY 2025-12-05 2:1).
- Found: coverage gaps DIA 85.8%, XLRE 90.2%, EEM 91.2%, COST 94.2% of regular-session minutes. EQUS.MINI volume is partial-venue.
- Open issue: 2025-07-03 (early close) has a bar after 13:00; 2024-10-21 missing one SPY minute.
- E00 (descriptive, dev only): break-even directional accuracy at 2 bp round trip is 77% at 1 min, 53.4% at 60 min, 51.2% open→close. Horizons < 15 min deprioritised.

## 2026-12-05 — Citation verification (independent agent)
- 14 references checked; all exist. Corrections applied to docs/01: GKX R² is not confined to small stocks (my claim was wrong;
  replaced with Avramov-Cheng-Metzker 2023 on trading profits); LLM look-ahead wording softened (Glasserman & Lin find in-sample
  "distraction" dominates; Lopez-Lira & Tang test post-cutoff); McLean-Pontiff 26%/58% split; Chordia et al. 5-60 min, 1996-2002 sample;
  Chague et al. 2020 working paper; Zeng et al. + PatchTST counterpoint; M6 journal citation. 17 references remain unverified (listed in docs/01).
- User feedback: single-model architecture is not a requirement. Added buy/hold/sell (triple-barrier) classifier arm to E01.
