# E01 — Results

Pre-registration: `E01_preregistration.md`, frozen at commit `6a17d56` before any real-label output was examined.
Run: 819 development sessions, 5 walk-forward folds, 569 out-of-sample sessions. Holdout not touched (`io.load_dev` + `assert_no_holdout`; sessions end before 2026-07-10). Raw output: `E01_results.json`; trials: `TRIALS.csv` (E01-*).

## 1. Leakage canaries (validity gate)

| Canary (h = 60) | Mean rank IC | 95% CI | Includes 0? |
|---|---|---|---|
| canary_ridge | -0.0007 | [-0.0077, +0.0063] | yes ✅ |
| canary_hgb | +0.0013 | [-0.0035, +0.0060] | yes ✅ |

Both CIs include 0, so the canaries pass. **Scope:** a model trained on shuffled labels cannot learn to use a leaked future feature, so the canaries only rule out leaks in the evaluation path (e.g. test labels reaching scores). Feature and label causality rests on the property tests (`tests/test_features_labels.py`, `tests/test_e01_components.py`). Reversal and momentum, which carry H1, are not fitted, so the canaries say nothing about them.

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

Holm p = 0.0125 is the resolution floor (25 × 1/2000 bootstrap resamples). Reversal 120m and close pass with raw p = 0.002 (Holm 0.042), close to the cutoff given Monte Carlo resolution. The five reversal tests use the same score on nested, overlapping labels: they are one finding, not five confirmations.

**Sample notes.** IC is averaged over all ~25 grid decisions per session; for `close` this mixes holding periods from 14 minutes to ~6 hours. Reversal (−ret_15m) is undefined at the first decision (09:45), so its IC excludes that cross-section, while momentum and the learned models include it.

## 3. Economics: dollar-neutral tercile portfolio

The strategy trades a subset of the IC decisions: non-overlapping trades every h minutes from 09:45, and for `close` a single decision at 10:00. Reversal never trades the 09:45 window (undefined score), so e.g. its 120m strategy trades 2 of 3 windows. The IC rows and the economic rows therefore describe different decision samples. "Ann. net" is the arithmetic mean daily return × 252, not compounded, which is why values below −100% appear.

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
| **Learned model adds value:** ridge/hgb/hgb_clf beats the better of reversal/momentum, paired CI excluding 0 | **Not met** (planned paired bootstrap, recovered by exact replay, §7). 0 of 15 learned-vs-reversal differences are positive; reversal is significantly better in 10 of 15. Applies to these pre-registered configurations (§6) |
| Prior: ~50% H1; if so, \|IC\| < 0.03 | Consistent: max \|IC\| = 0.0156 |

**Decision (per pre-registration):** the intraday cross-sectional direction track is deprioritised. The rank IC of the reversal rule is clearly significant, but the tercile portfolio's *gross* P&L is mostly indistinguishable from zero even before costs (gross annual CI excludes 0 only at 120m: [+0.1%, +8.8%]), and break-evens are 4–100× below the 2 bp bar (0.52 bp at 120m; 0.02–0.03 bp at 15–30m). This tests one crude, high-turnover portfolio rule; rough IC × cross-sectional dispersion arithmetic agrees that ≥ 2 bp is implausible at these ICs, so the decision does not depend on that choice. Next candidates: volatility forecasting, daily breadth, or stop.

## 5. Post-hoc diagnostic (not pre-registered)

`E01_reversal_robustness.json`: the reversal IC survives a 1-minute skip between the feature window and the decision (not bid-ask bounce), fresh-price-only rows and dropping the four assets with missing minutes (not staleness), and appears in both ETFs and single stocks. A 5-minute skip cuts it by more than half at 15m (+0.0143 → +0.0056). See `research_log.md` 2026-12-07.

## 6. Independent close-out review (2026-12-06)

A read-only quant-reviewer pass found no blocking bug. Verdicts: protocol adherence OK (frozen `src/`, runner and tests
unchanged since `6a17d56`; all run records clean at that commit; grids, folds, embargo, bootstrap and Holm as registered;
HGB deterministic); development-only split OK (guarded loader, capped session list, causal features, no validation→test
leakage); cost and turnover accounting OK (non-overlapping trades, charged session-end flatten, break-even = gross /
two-sided traded notional against a one-way rate; verified on synthetic perfect-foresight, inverted and constant signals).
Conclusions needed the wording fixes applied above (canary scope; IC vs trading samples; gross P&L; Holm near the line).

Further limitations noted, not changing the decision:
- Ridge chose α = 1e4, the top of the grid, in 19 of 25 selections. The grid does not bracket the optimum, and ridge/HGB
  minimise squared error on returns while being judged on rank IC. "Learned models do not add value" applies to these
  pre-registered configurations, not to learned models in general.
- Assets without a print within 5 bars of the decision are dropped from both the IC and the portfolio (mild knowledge of
  label existence); with delayed entries, holding periods can overlap slightly. Negligible for these liquid names.
- Test gaps: no unit tests for `fit_ridge`/`fit_hgb` selection-on-validation-only and refit, for `bootstrap_test`'s p-value,
  or showing that a canary can fail. Future experiments should add a positive control (a feature containing the label must
  be detected) and a one-step-forward shift control.
- The hindsight universe and the single regime (listed in the pre-registration) would both bias towards finding a signal, so
  they do not weaken the negative economic conclusion.

## 7. Learned model vs rule: pre-registered paired bootstrap (recovered by replay)

The original run did not save per-row scores. Because every E01 model is deterministic, `scripts/e01_paired_replay.py` re-ran the frozen code (`src/` and `run_e01.py` unchanged since `6a17d56`) on development data only. **Fidelity gate passed:** all 25 replayed (model, horizon) IC means, CIs and p-values equal `E01_results.json` exactly (max abs difference 0.0). The paired test is therefore the planned one, not an approximation. Scores are now saved in `data/processed/E01_oos_scores.npz` (gitignored). Output: `E01_paired_replay.json`.

Baseline at every horizon = reversal (higher OOS IC than momentum). Difference = learned − reversal per-session IC; stationary block bootstrap (mean block 10, 2,000 resamples), 569 sessions. *As planned* pairs each model's own per-session IC, as E01 computed it. *Same rows* (sensitivity, from the review) scores both models on identical rows, dropping 09:45 where reversal is undefined.

| Horizon | Learned | As planned: diff [95% CI] | Same rows: diff [95% CI] |
|---|---|---|---|
| 15 | ridge | -0.0079 [-0.0139, -0.0025] | -0.0077 [-0.0138, -0.0023] |
| 15 | hgb | -0.0086 [-0.0141, -0.0032] | -0.0083 [-0.0140, -0.0031] |
| 15 | hgb_clf | -0.0054 [-0.0113, -0.0002] | -0.0047 [-0.0103, +0.0006] |
| 30 | ridge | -0.0093 [-0.0154, -0.0034] | -0.0098 [-0.0160, -0.0038] |
| 30 | hgb | -0.0093 [-0.0154, -0.0037] | -0.0090 [-0.0150, -0.0032] |
| 30 | hgb_clf | -0.0077 [-0.0134, -0.0020] | -0.0069 [-0.0129, -0.0012] |
| 60 | ridge | -0.0102 [-0.0188, -0.0015] | -0.0102 [-0.0192, -0.0013] |
| 60 | hgb | -0.0108 [-0.0188, -0.0023] | -0.0104 [-0.0188, -0.0018] |
| 60 | hgb_clf | -0.0137 [-0.0211, -0.0059] | -0.0132 [-0.0208, -0.0053] |
| 120 | ridge | -0.0037 [-0.0172, +0.0109] | -0.0029 [-0.0167, +0.0120] |
| 120 | hgb | -0.0081 [-0.0192, +0.0027] | -0.0082 [-0.0196, +0.0030] |
| 120 | hgb_clf | -0.0060 [-0.0175, +0.0047] | -0.0066 [-0.0181, +0.0038] |
| close | ridge | -0.0181 [-0.0376, +0.0018] | -0.0181 [-0.0379, +0.0018] |
| close | hgb | -0.0103 [-0.0236, +0.0026] | -0.0103 [-0.0238, +0.0029] |
| close | hgb_clf | -0.0183 [-0.0314, -0.0050] | -0.0181 [-0.0316, -0.0047] |

**Result:** in 0 of 15 comparisons (either variant) does a learned model beat reversal; every point estimate is negative (−0.003 to −0.018). Reversal is significantly *better* (CI below 0) in 10 of 15 as planned and 9 of 15 on same rows (concentrated at 15–60m). The pre-registration did not specify a multiplicity correction for this secondary test; with Holm over the 15, 3 (as planned) and 3 (same rows) remain significant in reversal's favour. The 09:45 sample difference flagged by the review changes nothing material.
