# P0 mutation testing (mutmut 2.5, run on isolated copies of the repo)

## Round 1 — commit 50f2455 (before review fixes)
Runner: module-specific test files, `-k 'not coverage'`; the real-data integration test was NOT included (no data in the copies),
so mutants of the SPLITS table could only be killed by it and are expected survivors here.

| Module | Mutants | Killed | Suspicious (slow) | Survived |
|---|---|---|---|---|
| labels.py | 76 | 48 | 3 | 25 |
| features.py | 115 | 94 | 8 | 13 |
| panel.py | 74 | 66 | 1 | 7 |
| accounting.py | 62 | 53 | 2 | 7 |
| stats.py | 78 | 46 | 3 | 29 |
| corporate_actions.py | 85 | 35 | 2 | 48 |
| **Total** | **490** | **342 (70%)** | 19 | 129 |

### What the survivors revealed (and what was done)
- **Untested boundaries:** the first valid value of every rolling window and lookback; `ret_since_open` exactly at the first bar;
  only `ret_5m` had an oracle (changing the 15/30-min lookback constants went unnoticed). → `tests/test_mutation_gaps.py`.
- **Untested fault case:** an asset with *no trades in a session* (halt). → new fault-injection test.
- **rank IC:** NaN on only one side, a too-small row followed by valid rows, constant predictions. → edge-case tests.
- **Bootstrap:** block structure and CI quantiles were weakly constrained. → exact-structure tests and a normal-theory CI check.
- **Real bug found:** `stats.sharpe` returned ~8.7e16 for a constant return series (floating-point sd ≈ 1e-18 instead of 0). Fixed.
- **Equivalent / benign mutants (not fixable by tests):** error-message text, `frozen=False` on the dataclass, sentinel values
  (-1 vs -2) that are masked downstream, and `Split.source` strings.
- **Split dates:** killed only by `tests/test_real_data.py` (which checks the gap guard flags exactly the table's splits).

Labels survivors were on the pre-review label logic, which was rewritten (horizon now measured from the actual entry).

## Round 2
See below once re-run on the fixed code.
