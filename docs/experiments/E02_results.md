# E02 — Results

Pre-registration: `E02_preregistration.md` (frozen at `a4bb468`). Source: `E02_results.json`. OOS sessions per horizon: {'1': 569, '5': 569}. Development data only; holdout untouched.

## 1. Validity gate (H = 1)

| Control | Requirement | Result | Pass |
|---|---|---|---|
| Canary ridge | CI includes 0 | -0.0062 [-0.0274, +0.0163] | True |
| Canary hgb | CI includes 0 | -0.0003 [-0.0167, +0.0170] | True |
| Positive control | IC > 0.2 | +0.5722 | True |
| Shift control | \|IC − reversal_1d IC\| > 0.05 | -0.6527 vs -0.0018 | True |

All controls pass: **the run is valid.**

## 2. Primary test: mean per-session rank IC (Holm over 8)

| Model | H | IC | 95% CI | p | p (Holm) | Pass H1 | Rows |
|---|---|---|---|---|---|---|---|
| reversal_1d | 1 | -0.0018 | [-0.0274, +0.0250] | 0.8845 | 1.0000 | no | 17010 |
| reversal_1d | 5 | +0.0008 | [-0.0239, +0.0251] | 0.9510 | 1.0000 | no | 16890 |
| reversal_5d | 1 | +0.0088 | [-0.0170, +0.0350] | 0.5180 | 1.0000 | no | 17010 |
| reversal_5d | 5 | +0.0355 | [-0.0062, +0.0768] | 0.0965 | 0.7720 | no | 16890 |
| ridge | 1 | -0.0017 | [-0.0232, +0.0202] | 0.8715 | 1.0000 | no | 17010 |
| ridge | 5 | +0.0086 | [-0.0261, +0.0422] | 0.6315 | 1.0000 | no | 16890 |
| hgb | 1 | -0.0062 | [-0.0268, +0.0148] | 0.5660 | 1.0000 | no | 17010 |
| hgb | 5 | +0.0028 | [-0.0316, +0.0387] | 0.8745 | 1.0000 | no | 16890 |

Holm floor = 8 × 1/2000 = 0.004. The two reversal rules are one family of evidence.

## 3. Economics: dollar-neutral tercile portfolio (open to open, dividends as entitled cash)

Economic results for `reversal_1d` and `reversal_5d` are **exploratory, not confirmatory**: their break-evens were seen in the first smoke run (see the pre-registration's exposure record). They cannot by themselves meet the economic criterion.

| Model | H | Break-even 1-way (bp) [95% CI] | Turnover/day | Sharpe 0 bp | Sharpe 2.5 bp | Ann. net @2.5 bp (arith.) [95% CI] | Missing |
|---|---|---|---|---|---|---|---|
| reversal_1d (exploratory) | 1 | -0.07 [-4.15, 4.08] | 1.290 | -0.02 | -0.92 | -8.3% [-21.3%, +5.1%] | 0 |
| reversal_1d (exploratory) | 5 | 1.16 [-6.67, 8.23] | 0.261 | +0.18 | -0.21 | -0.9% [-6.0%, +3.8%] | 0 |
| reversal_5d (exploratory) | 1 | 1.39 [-6.54, 9.20] | 0.566 | +0.21 | -0.17 | -1.6% [-12.7%, +9.7%] | 0 |
| reversal_5d (exploratory) | 5 | 11.55 [-1.00, 25.05] | 0.265 | +1.04 | +0.82 | +6.0% [-2.3%, +15.5%] | 0 |
| ridge | 1 | -0.73 [-4.71, 3.03] | 1.074 | -0.24 | -1.05 | -8.7% [-19.2%, +1.4%] | 0 |
| ridge | 5 | 10.00 [-11.06, 30.81] | 0.143 | +0.53 | +0.40 | +2.7% [-4.8%, +10.3%] | 0 |
| hgb | 1 | -1.72 [-5.41, 1.79] | 1.113 | -0.66 | -1.61 | -11.8% [-22.0%, -2.0%] | 0 |
| hgb | 5 | 0.92 [-14.49, 15.57] | 0.203 | +0.08 | -0.14 | -0.8% [-8.6%, +6.7%] | 0 |

## 4. Learned model vs the better rule (paired, same rows)

| H | Learned | Baseline | Mean IC difference [95% CI] | p |
|---|---|---|---|---|
| 1 | ridge | reversal_5d | -0.0105 [-0.0358, +0.0142] | 0.4165 |
| 1 | hgb | reversal_5d | -0.0150 [-0.0476, +0.0140] | 0.3475 |
| 5 | ridge | reversal_5d | -0.0269 [-0.0799, +0.0277] | 0.3500 |
| 5 | hgb | reversal_5d | -0.0327 [-0.0782, +0.0133] | 0.1665 |

## 6. Comparison with the frozen success criteria

| Criterion | Outcome |
|---|---|
| Signal exists (any Holm p < 0.05) | **Not met** |
| Economically interesting (H1 pass, break-even ≥ 5 bp, net CI @2.5 bp > 0, hindsight check positive) | **Not met** |
| Learned model adds value (paired CI > 0) | **Not met** |

**Decision mapping (pre-registered):** No signal: inconclusive for IC below ~0.03. Close direction research on these 30 assets. Buying broader data is a judgment call this result neither supports nor rules out.


---
## Notes added after the run (not part of the mechanical report; they do not change any criterion outcome)
- **Verification:** the criterion outcomes above were re-derived directly from `E02_results.json`.
  - 0 of 8 tests with Holm p < 0.05; lowest raw p = 0.097 (reversal_5d, H = 5).
  - No economic or paired-test candidates; hindsight check not triggered.
  - All four controls pass; the shift control's IC of −0.65 confirms the timing alignment is live.
  - 12 E02 rows in `TRIALS.csv`, all at clean commit `f5c1c29`; the code was unchanged since the freeze `a4bb468`.
- **Power was overstated in the pre-registration.**
  - It assumed SE ≈ 0.0078 (independent assets, independent days). The bootstrap CIs imply SE 0.011–0.013 at H = 1 and
    0.012–0.021 at H = 5: the 30 assets share common factors, and labels overlap at H = 5.
  - The realised minimum detectable IC (80% power, Holm over 8) is about **0.045 at H = 1 and 0.05–0.08 at H = 5**, not 0.028.
  - The null is therefore weaker evidence than stated. It rules out only large daily effects in this universe.
  - reversal_5d at H = 5 (IC +0.0355, CI [−0.006, +0.077]) is not significant, but is compatible with an effect of the size the
    literature reports.
- **Exposure consistency:** the reversal rules' real break-evens (−0.07, 1.16, 1.39, 11.55 bp) match those disclosed from the
  first smoke run (−0.07, 1.16, 1.39, 11.50 bp; the small change comes from the later closable-session fix). No other
  real-data result had been seen.
- **Exploratory economics (reversal rules; not confirmatory):** reversal_5d at H = 5 has break-even 11.55 bp
  [−1.0, 25.1] and net +6.0%/yr at 2.5 bp [−2.3%, +15.5%]. Neither CI excludes 0, and the H1 test for this pair failed, so it does
  not meet the economic criterion even before the exposure is considered.
