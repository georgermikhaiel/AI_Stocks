# E01 — Results

Pre-registration: `E01_preregistration.md`, frozen at commit `6a17d56` before any real-label output was examined.
Run: 819 development sessions, 5 walk-forward folds, 569 out-of-sample sessions. Holdout not touched (`io.load_dev` + `assert_no_holdout`; sessions end before 2026-07-10). Raw output: `E01_results.json`; trials: `TRIALS.csv` (E01-*).

## 1. Leakage canaries (validity gate)

| Canary (h = 60) | Mean rank IC | 95% CI | Includes 0? |
|---|---|---|---|
| canary_ridge | -0.0007 | [-0.0077, +0.0063] | yes ✅ |
| canary_hgb | +0.0013 | [-0.0035, +0.0060] | yes ✅ |

Both CIs include 0 → **the run is valid.**

## 2. Primary test: mean per-session rank IC (Holm across 25 tests)

| Model | Horizon | IC | 95% CI | p | p (Holm) | Pass H1 |
|---|---|---|---|---|---|---|
| reversal | 15 | +0.0143 | [+0.0080, +0.0209] | 0.0005 | 0.0125 | **yes** |
| reversal | 30 | +0.0154 | [+0.0091, +0.0218] | 0.0005 | 0.0125 | **yes** |
| reversal | 60 | +0.0156 | [+0.0089, +0.0221] | 0.0005 | 0.0125 | **yes** |
| reversal | 120 | +0.0107 | [+0.0042, +0.0177] | 0.0020 | 0.0420 | **yes** |
| reversal | close | +0.0105 | [+0.0044, +0.0169] | 0.0020 | 0.0420 | **yes** |
| momentum | 15 | -0.0048 | [-0.0099, +0.0004] | 0.0690 | 0.8970 | no |
| momentum | 30 | -0.0078 | [-0.0148, -0.0006] | 0.0335 | 0.5610 | no |
| momentum | 60 | -0.0076 | [-0.0173, +0.0020] | 0.1105 | 1.0000 | no |
| momentum | 120 | -0.0055 | [-0.0184, +0.0084] | 0.4235 | 1.0000 | no |
| momentum | close | -0.0088 | [-0.0259, +0.0064] | 0.3055 | 1.0000 | no |
| ridge | 15 | +0.0065 | [+0.0009, +0.0124] | 0.0260 | 0.4680 | no |
| ridge | 30 | +0.0061 | [-0.0002, +0.0128] | 0.0635 | 0.8890 | no |
| ridge | 60 | +0.0054 | [-0.0040, +0.0152] | 0.2625 | 1.0000 | no |
| ridge | 120 | +0.0070 | [-0.0059, +0.0205] | 0.2985 | 1.0000 | no |
| ridge | close | -0.0076 | [-0.0258, +0.0105] | 0.3995 | 1.0000 | no |
| hgb | 15 | +0.0058 | [+0.0005, +0.0112] | 0.0330 | 0.5610 | no |
| hgb | 30 | +0.0061 | [+0.0004, +0.0116] | 0.0330 | 0.5610 | no |
| hgb | 60 | +0.0048 | [-0.0032, +0.0133] | 0.2465 | 1.0000 | no |
| hgb | 120 | +0.0026 | [-0.0070, +0.0117] | 0.6015 | 1.0000 | no |
| hgb | close | +0.0002 | [-0.0114, +0.0109] | 0.9705 | 1.0000 | no |
| hgb_clf | 15 | +0.0089 | [+0.0042, +0.0133] | 0.0005 | 0.0125 | **yes** |
| hgb_clf | 30 | +0.0077 | [+0.0028, +0.0126] | 0.0040 | 0.0760 | no |
| hgb_clf | 60 | +0.0019 | [-0.0044, +0.0082] | 0.5300 | 1.0000 | no |
| hgb_clf | 120 | +0.0047 | [-0.0046, +0.0142] | 0.3115 | 1.0000 | no |
| hgb_clf | close | -0.0078 | [-0.0200, +0.0046] | 0.2180 | 1.0000 | no |

Holm p = 0.0125 is the resolution floor (25 × 1/2000 bootstrap resamples).

## 3. Economics: dollar-neutral tercile portfolio

| Model | Horizon | Break-even one-way (bp) | Turnover/day | Sharpe 0 bp | Sharpe 1 bp | Ann. net @1 bp | 95% CI @1 bp |
|---|---|---|---|---|---|---|---|
| reversal | 15 | 0.03 | 30.6 | +0.43 | -14.00 | -74.5% | [-81.0%, -67.6%] |
| reversal | 30 | 0.02 | 14.8 | +0.11 | -6.84 | -36.8% | [-43.7%, -29.8%] |
| reversal | 60 | 0.28 | 7.1 | +1.20 | -3.05 | -12.8% | [-18.5%, -7.1%] |
| reversal | 120 | 0.52 | 3.3 | +1.24 | -1.17 | -4.0% | [-8.2%, +0.5%] |
| reversal | close | -0.04 | 2.0 | -0.05 | -1.08 | -5.3% | [-10.8%, +0.0%] |
| momentum | 15 | 0.32 | 6.3 | +0.94 | -1.93 | -10.8% | [-17.0%, -4.4%] |
| momentum | 30 | 0.17 | 4.9 | +0.38 | -1.80 | -10.1% | [-16.1%, -4.0%] |
| momentum | 60 | 0.20 | 3.8 | +0.35 | -1.43 | -7.8% | [-14.1%, -1.7%] |
| momentum | 120 | 0.46 | 3.1 | +0.68 | -0.79 | -4.2% | [-11.5%, +2.7%] |
| momentum | close | 0.06 | 2.0 | +0.06 | -0.97 | -4.8% | [-10.2%, +0.6%] |
| ridge | 15 | 0.04 | 23.7 | +0.49 | -10.86 | -57.1% | [-64.4%, -49.1%] |
| ridge | 30 | 0.17 | 10.4 | +0.87 | -4.23 | -21.7% | [-29.1%, -13.3%] |
| ridge | 60 | 0.05 | 5.3 | +0.13 | -2.49 | -12.7% | [-19.2%, -5.8%] |
| ridge | 120 | 0.12 | 3.0 | +0.16 | -1.23 | -6.7% | [-13.3%, +0.2%] |
| ridge | close | -0.31 | 2.0 | -0.30 | -1.26 | -6.6% | [-13.6%, +0.7%] |
| hgb | 15 | 0.07 | 27.3 | +1.08 | -14.43 | -63.8% | [-69.4%, -58.0%] |
| hgb | 30 | 0.17 | 12.5 | +1.19 | -5.69 | -26.0% | [-32.7%, -18.9%] |
| hgb | 60 | -0.01 | 6.0 | -0.02 | -3.61 | -15.2% | [-20.5%, -9.4%] |
| hgb | 120 | 0.11 | 3.6 | +0.22 | -1.80 | -8.0% | [-14.4%, -2.1%] |
| hgb | close | 0.16 | 2.0 | +0.21 | -1.13 | -4.2% | [-9.5%, +1.5%] |
| hgb_clf | 15 | 0.15 | 27.1 | +2.21 | -12.23 | -57.9% | [-63.6%, -51.7%] |
| hgb_clf | 30 | 0.12 | 14.2 | +0.88 | -6.47 | -31.6% | [-37.4%, -25.3%] |
| hgb_clf | 60 | 0.07 | 7.5 | +0.29 | -3.84 | -17.6% | [-22.7%, -12.2%] |
| hgb_clf | 120 | 0.39 | 4.1 | +1.01 | -1.58 | -6.3% | [-11.6%, -0.9%] |
| hgb_clf | close | -0.69 | 2.0 | -0.93 | -2.27 | -8.5% | [-13.2%, -3.9%] |

## 4. Comparison with the frozen success criteria

| Criterion (pre-registered) | Outcome |
|---|---|
| **Signal exists:** H1, any of 25 tests with Holm p < 0.05 | **Met.** 6 pass: reversal 15, reversal 30, reversal 60, reversal 120, reversal close, hgb_clf 15 |
| **Economically interesting:** a passing test with break-even ≥ 2 bp one-way *and* net return CI at 1 bp excluding 0 | **Not met.** Highest break-even among passing tests: 0.52 bp; every annualised net return at 1 bp is negative as a point estimate (best −4.0%), and no CI lies entirely above 0 |
| **Learned model adds value:** ridge/hgb/hgb_clf beats the better of reversal/momentum, paired CI excluding 0 | **Not met.** Every learned model's IC is below reversal's at the same horizon (best: hgb_clf 15m +0.0089 vs reversal +0.0143). The paired bootstrap was not run because per-row scores were not saved; with every learned point estimate below reversal, it could not show a learned model ahead |
| Prior: ~50% H1; if so, \|IC\| < 0.03 | Consistent: max \|IC\| = 0.0156 |

**Decision (per pre-registration):** the intraday cross-sectional direction track is deprioritised. The signal is real but about an order of magnitude too small to cover costs. Next candidates: volatility forecasting, daily breadth, or stop.

## 5. Post-hoc diagnostic (not pre-registered)

`E01_reversal_robustness.json`: the reversal IC survives a 1-minute skip between the feature window and the decision (not bid-ask bounce), fresh-price-only rows and dropping the four assets with missing minutes (not staleness), and appears in both ETFs and single stocks. A 5-minute skip cuts it by more than half at 15m (+0.0143 → +0.0056). See `research_log.md` 2026-12-07.
