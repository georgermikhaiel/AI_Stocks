# Direction prediction on 30 US assets: close-out (negative result)

*Date: 2026-12-07 · Status: closes the direction-prediction track (E00–E02). Development data only; the holdout
(2026-07-10 … 2026-11-13) has never been loaded.*

---

## 0. Summary

**Question.** Can a model trained on 1-minute market data for 30 large US stocks and ETFs predict their *relative* future
returns out of sample well enough to pay realistic trading costs?

**Answer, for this data: no.** Three pre-registered steps found:

| Step | Horizon | Signal (rank IC, Holm-corrected) | Pays costs? | Learned model beats simple rule? |
|---|---|---|---|---|
| E00 (descriptive) | 1 min … 1 session | — | Horizons < 15 min need 57–77% directional accuracy just to break even | — |
| E01 (intraday) | 15 min … close | **Yes**: short-term reversal, IC +0.010 … +0.016 | **No**: break-even ≤ 0.52 bp one-way vs ≥ 2 bp required | **No**: 0 of 15 better; rule significantly better in 10 of 15 |
| E02 (daily) | 1 and 5 sessions | **No**: 0 of 8 significant, lowest raw p 0.097 | **No** candidate | **No**: all 4 differences negative, CIs include 0 |

The roadmap's global stop rule (`01_initial_research_report.md` §11) applies: no model beat the best simple baseline with a
CI excluding zero at any horizon, and the only real signal is far too small to trade. **Direction prediction on this
universe is closed.** The next track is volatility forecasting (`experiments/E03_preregistration_DRAFT.md`).

---

## 1. What was tested

All experiments share one discipline: frozen pre-registration before any real-label result; expanding walk-forward with
embargo; hyperparameters chosen on inner validation only; stationary block bootstrap over sessions for every CI; Holm
correction across the primary tests; every evaluated configuration logged in `experiments/TRIALS.csv` (40 so far).

- **E00** (`experiments/E00_horizon_cost_diagnostic.csv`): descriptive. Volatility and break-even accuracy by horizon.
  Ruled out horizons under ~15 minutes before any model was trained.
- **E01** (`experiments/E01_results.md`): intraday cross-sectional direction. Reversal, momentum, ridge, gradient-boosted
  trees (regression and buy/hold/sell classifier) on identical multi-scale inputs; 5 horizons; 25 primary tests; 569 OOS sessions.
- **E02** (`experiments/E02_results.md`): daily cross-sectional direction. Two reversal rules, ridge, gradient-boosted
  trees; next-day and next-week horizons; dividend-aware labels; entry at the next open; staggered tranches; 8 primary tests.

## 2. Findings

1. **Intraday reversal is real but untradeable.** Assets that outperformed over the last 15 minutes tend to underperform
   slightly over the next 15 minutes to the close (IC ≈ +0.015). It survives robustness checks (not bid-ask bounce, not stale
   prices; present in both ETFs and single stocks). A dollar-neutral tercile portfolio earns at most 0.52 bp per unit traded,
   4–100× below the 2 bp bar; its *gross* P&L is mostly indistinguishable from zero even before costs.
2. **No daily signal detected.** The best daily result (5-day reversal, 5-day horizon, IC +0.036, CI [−0.006, +0.077]) is not
   significant. Its exploratory economics (break-even 11.6 bp, CI [−1.0, +25.1]) are not blind and not significant.
3. **Learning did not help.** In 19 learned-vs-rule comparisons across E01 and E02, no learned model beat the simple rule; in
   E01 the rule was significantly better in 10. This applies to the pre-registered configurations (pooled ridge and
   gradient-boosted trees on generic inputs), not to learned models in general.

## 3. What this does and does not show

- **Power limits the daily null.** The E02 pre-registration assumed independent assets and days (SE 0.0078). Realised SEs
  were 0.011–0.021, because the 30 assets share common factors and next-week labels overlap. The smallest reliably detectable
  daily IC was ≈ 0.045 (next day) and 0.05–0.08 (next week). Daily reversal effects of the size reported in the literature are
  **not ruled out**; only large ones are.
- **Breadth is narrow.** About half the universe is correlated ETFs; effective breadth is ~8–12 independent bets. The
  fundamental law (IR ≈ IC × √breadth) says a broader universe is the main lever. That would require buying data. These
  results neither support nor rule out that spend.
- **One regime, hindsight universe.** 2023–2026 is one bull-market regime with two sharp shocks, and the 30 names were
  chosen in 2026. Both biases favour *finding* a signal, so they do not weaken the negative conclusion.
- **Costs are assumed, not measured.** 1–5 bp one-way, proportional, no quote data, no borrow costs. Calibration would
  only matter if something came close; nothing did.
- **Not tested:** neural cross-asset models, foundation-model benchmarks, self-supervised pretraining. Each was gated on the
  simpler models first showing a tradeable signal to improve on. With E01's best IC, IC × cross-sectional dispersion
  arithmetic puts break-even far below cost even if a better model doubled the IC, so these experiments were dropped rather than run.

## 4. Process lessons worth keeping

- **Smoke runs must permute everything that carries information.** E02's first smoke run permuted labels but not the portfolio
  returns, exposing four real break-evens. It was disclosed, and those results were reported as exploratory.
- **A global-permutation null hides cross-asset dependence.** It reproduced the naive SE (0.0084 vs 0.0078) and so did not catch
  the overstated power. Future power estimates should use a null that keeps each session's cross-section intact (whole-session
  label permutation, or block bootstrap of a placebo score's per-session IC).
- **Validity checks have a false-alarm rate.** Two canaries at 95% invalidate a clean run 5–10% of the time; a 30-seed study
  confirmed nominal behaviour, and the rule was not loosened after a failure.
- **Save per-row scores.** E01's paired test had to be recovered by exact deterministic replay.
- **Positive and shift controls** (added in E02) confirmed that the pipeline can detect a planted signal (IC +0.57) and that the
  label timing is live (IC −0.65 with one-session look-ahead).
- **Mutation testing** of dividend, embargo and accounting code caught real off-by-one risks before any run.

## 5. Decision

- Direction-prediction research on these 30 assets is **closed**. The holdout stays locked; there is no direction model worth
  spending it on.
- **No data is bought now.** A broader daily universe remains an option for later and needs its own pre-registration and
  approval.
- **Next: E03, volatility forecasting** (draft). Volatility is well known to be predictable. The project's main
  remaining question — does a learned cross-asset model add anything over a strong simple baseline? — can be tested there
  with real statistical power. It also serves the goal of a system that knows when it lacks information.
