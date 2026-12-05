# Autonomous AI Stock Trading — Initial Research Report (Deliverable 1)

*Date: 2026-12-05 · Status: research and design only. No model has been trained. Everything under "Verified" below was actually run; everything else is a proposal.*

---

## 0. Summary

1. **An autonomous AI that reliably makes money trading these 30 large US stocks and ETFs from 1-minute bars is very unlikely.** These are among the most efficiently priced securities in the world. The evidence from academic work, competitions and retail day-trading outcomes points the same way. I would bet against a durable, cost-surviving edge at **horizons under about 30 minutes**. My own measurements on your data (§4.3) show why: at 1 minute, a forecaster would need to call the direction right **~77% of the time** just to break even after 2 bp round-trip costs. At 60 minutes it needs ~53.4%, and over a full trading day ~51.2%.
2. **The project is still worth doing, but the question needs to change.** Instead of "build a profitable autonomous trader", ask: *"Does a model trained on cross-asset market data learn information that predicts future returns out of sample, beyond simple baselines? If it does, does any of it survive realistic costs at some horizon?"* That question has an answer we can defend whichever way it comes out, and getting there teaches you the whole stack.
3. **Recommended architecture, to investigate rather than to trust:** one **cross-asset neural forecaster** (shared temporal encoder per asset, then attention across assets) that outputs **probability distributions (quantiles) of forward returns at several horizons**. A thin **deterministic, cost-aware decision layer and an independent risk layer** sit on top of it. This is the closest defensible version of "one model makes most of the decisions". It has to beat **ridge regression and LightGBM given the same inputs** before it earns more complexity. Full deep RL is *not* recommended (§6).
4. **Statistical power is the binding constraint, not compute.** Your 819 development sessions (≈3.25 years) give a standard error of about **±0.55 on an annualised Sharpe ratio**. The 90-session holdout gives about **±1.7**. So the holdout can catch a disaster, but it cannot *prove* a modest edge. Prediction-level metrics (information coefficient, out-of-sample R²) have much more statistical power, so they become the primary scientific evidence.
5. **Data problems found today:** prices are **not split-adjusted** (NVDA 10:1, WMT 3:1, and 2:1 splits on XLB/XLE/XLK/XLU/XLY in Dec 2025). Some symbols are **missing 6–14% of regular-session minutes** (DIA, XLRE, EEM, COST). **EQUS.MINI volume is a fraction of total consolidated volume**, because it only includes some venues. Choosing these 30 symbols in 2026 also introduces **survivorship/hindsight bias**.
6. **First experiment (E01):** a pre-registered, walk-forward "signal existence and economics" study. Five baselines (zero forecast, a reversal rule, a momentum rule, ridge, LightGBM) on identical inputs, across 5–390 minute horizons. It reports information coefficient with block-bootstrap confidence intervals and a **break-even cost per trade**. No neural network until E01 sets the bar.

---

## 1. What has been verified (actually run)

| Check | Result |
|---|---|
| File integrity | SHA-256 `9ca94340…7890970` matches the Databento manifest |
| Rows (all hours) | **11,502,572** (07:00–19:59 ET, extended hours included) |
| Rows (regular session 09:30–16:00 ET) | **10,408,704** — consistent with the "~10.36 M" reported earlier, but not identical |
| Symbols | 30, one instrument_id each, one publisher (EQUS.MINI), no duplicate (symbol, minute) rows, 0 OHLC violations |
| Date range | 2023-04-03 → **2026-11-13** (the last session; the file name says 11-15, which is a weekend) |
| Sessions | **909**. Early-close days detected correctly (Jul 3, day after Thanksgiving, Dec 24). 2024-10-21 is missing one SPY minute. 2025-07-03 has a stray bar after the close (to investigate) |
| Protected holdout | Final 90 sessions = **2026-07-10 → 2026-11-13**, written to `data/holdout_locked/` and kept out of git. Development = 819 sessions, 2023-04-03 → 2026-07-09 |
| Split adjustment | **Not adjusted.** Detected splits listed in §0.5 |
| Coverage (dev, regular session, vs SPY) | DIA 85.8%, XLRE 90.2%, EEM 91.2%, COST 94.2%, XLY 97.5%; most others ≈100%. A missing bar means *no trade on the included venues in that minute*, not a feed outage |
| Volume | SPY median 1-min volume on EQUS.MINI ≈ 4.8 k shares. That is far below consolidated SPY volume, so **treat volume as a relative-activity signal, not as market volume** |

Script: `scripts/verify_and_split.py` → `data/dataset_report.json`. I looked only at counts and calendar facts in the holdout period, never at prices or returns.

---

## 2. Feasibility: an honest assessment

### 2.1 Why this is hard
- **Market efficiency, adaptively.** Predictability exists, but it is small, unstable over time, and gets competed away (Lo's *Adaptive Markets Hypothesis*, 2004). Anomaly returns are about 26% lower out of sample and about 58% lower after academic publication (McLean & Pontiff, 2016, *J. Finance*). The 26% is the upper bound on data-mining bias; the further drop is attributed to publication. Most published anomalies do not replicate once microcaps are handled properly (Hou, Xue & Zhang, 2020, *RFS*).
- **Signal-to-noise.** Monthly stock-return R² from the best machine-learning model in the most cited study is **~0.4%** (Gu, Kelly & Xiu, 2020, *RFS*). Their forecast fit is *not* confined to small stocks: R² is about 0.5–0.7% among the largest 1,000. However, *trading profits* from ML signals concentrate in hard-to-arbitrage stocks, and they shrink sharply with value-weighting, excluding microcaps, and costs (Avramov, Cheng & Metzker, 2023, *Management Science*). Your universe is mega-cap and hyper-liquid, at the hard end of this.
- **Speed of convergence.** For 150 large NYSE stocks (1996–2002), order imbalance predicts returns at very short horizons, but prices adjust within roughly 5–60 minutes, and the effect weakened over the sample (Chordia, Roll & Subrahmanyam, 2005, *JFE*). The data is old, but markets have only become faster since. Whatever exists at 1–5 minutes is harvested by firms with co-location, full order-book data and sub-millisecond execution.
- **Nonstationarity.** Return distributions are heavy-tailed, volatility clusters, and relationships between assets drift (Cont, 2001, *Quant. Finance*). A model fitted on 2023–2026 is fitted to essentially **one macro regime** (a post-2022 bull market with sharp shocks in Aug 2024 and Apr 2025). It has never seen a bear market.
- **Costs dominate at short horizons.** Many anomalies stop being profitable after costs (Novy-Marx & Velikov, 2016, *RFS*). See §4.3 for your data.
- **Retail outcomes.** In Taiwan, fewer than 1% of day traders show predictable, persistent profitability net of fees (Barber, Lee, Liu & Odean, 2014, *J. Financial Markets*). Among Brazilian equity-index-futures day traders who started in 2013–2015 and persisted for 300+ days, 97% lost money (Chague, De-Losso & Giovannetti, 2020, working paper).
- **Forecasting is not investing.** In the M6 live financial competition (2022–23, ~100 assets), participants struggled to beat the market, and the link between forecast skill and investment returns was weak (Makridakis et al., 2025, *IJF* 41(4)). A follow-up argues that extreme Sharpe ratios in the competition do not necessarily indicate skill (Staněk, 2024, arXiv:2412.04490).
- **Backtests lie by default.** With enough trials, a high in-sample Sharpe ratio is almost guaranteed (Bailey, Borwein, López de Prado & Zhu, 2017, *J. Comp. Finance*; Harvey, Liu & Zhu, 2016, *RFS*). Arnott, Harvey & Markowitz (2019, *JFDS*) give a backtesting protocol we will follow.

### 2.2 What a retail developer *can* realistically achieve
| Achievement (your §8 ladder) | Realistic? |
|---|---|
| 1. Learn patterns in historical data | Yes, trivially. It proves nothing on its own |
| 2. Predict future outcomes out of sample | **Plausible at a small, statistically detectable level** (e.g. rank IC 0.01–0.03) at some horizons, especially cross-sectional/relative and volatility forecasts |
| 3. Economically useful decisions | **Uncertain.** Most likely at ≥60-minute or multi-day horizons with low turnover, or as risk/volatility timing rather than direction-picking |
| 4. Profitable historical simulation | Easy to fake and hard to make honest. Only meaningful under the protocol in §7 |
| 5. Prospective paper-trading performance | Feasible to run, but months of paper trading cannot statistically confirm a modest edge (power analysis §7.4) |
| 6. Real-world profitability | Out of scope. Neither the data nor the timeline can establish it |

**More defensible objective, proposed:** *build an evidence-generating research system that measures, with honest uncertainty, how much out-of-sample predictive and economic value a learned cross-asset model extracts beyond simple baselines, and that runs autonomously in paper trading if and only if the evidence warrants it.* A well-documented negative result counts as success under this objective.

---

## 3. Survey of approaches

### 3.1 Categories and evidence

| Family | Examples | Evidence of *financial* usefulness | Fit for you |
|---|---|---|---|
| Linear / shrinkage | Ridge, LASSO, PCA regression | Hard-to-beat baselines; most reproducible | **Must-have baseline** |
| Gradient-boosted trees | LightGBM, CatBoost, XGBoost | Strong on typical tabular data (Grinsztajn et al., NeurIPS 2022; won M5). CatBoost beat zero-shot TSFMs on daily excess returns at every window, though CatBoost itself was slightly negative in R² (Rahimikia et al., 2025, preprint arXiv:2511.18578) | **Must-have baseline**, cheap on CPU |
| Feed-forward NN on features | Gu-Kelly-Xiu "NN3" | Best in GKX (2020), on monthly cross-sections | Good reference design |
| Sequence models | LSTM/GRU, TCN, small Transformers, PatchTST | Mixed. One-layer linear models beat the Transformers tested on long-horizon benchmarks (Zeng et al., AAAI 2023), but PatchTST (Nie et al., 2023) answered with a better Transformer. Neither result is about financial returns | Candidate, kept small |
| Cross-asset / graph models | Attention across assets, GNNs over sector graphs | Plausible, but the evidence is mostly preprints with weak baselines | **Core candidate**. Matches your "relationships between assets" goal |
| Self-supervised pretraining | Masked modeling, contrastive learning on returns | Helps when labels are scarce; little rigorous evidence in finance | Optional add-on (E04) |
| Time-series foundation models (zero-shot or fine-tuned) | Chronos (Ansari et al., TMLR 2024), TimesFM (Das et al., ICML 2024), Moirai, Kronos (Shi et al., AAAI 2026, pretrained on 12B K-lines) | **Weak on returns.** Chronos and TimesFM zero-shot have *negative* OOS R² on daily excess returns (Rahimikia et al., 2025). Gains over a random walk are "small and sparse" on five large caps, with few statistically significant (Noguer i Alonso & Franklin, 2026, preprint arXiv:2606.27100). Kronos reports gains, but these are the authors' own claims | **Cheap benchmark only** (E03). Also, their pretraining data may overlap our test period |
| Image-based CNN | "(Re-)Imag(in)ing Price Trends" (Jiang, Kelly & Xiu, JF 2023) | Real published result, but at daily/weekly horizons across thousands of stocks | Interesting given your computer-vision background. Low priority with 30 assets |
| Direct utility optimisation | Moody & Saffell (2001, IEEE TNN) "direct reinforcement"; differentiable Sharpe-with-costs losses | Sound idea. Optimises what you actually care about, but with noisier gradients | **Candidate variant** of the core model (E05) |
| Deep RL (DQN, PPO, SAC) | FinRL and many papers | Mostly weak baselines and in-sample evaluation. Little credible out-of-sample evidence | **Not recommended** (§6) |
| Limit-order-book deep learning | DeepLOB (Zhang, Zohren & Roberts, IEEE TSP 2019); Sirignano & Cont (QF 2019) | Genuine, "universal" short-horizon signal, but at tick/second horizons that need L2 data and fast execution | Not reachable at retail latency |
| LLMs | GPT news sentiment (Lopez-Lira & Tang, 2023); LLM "agent traders" | **Look-ahead risk:** a backtest inside the model's training period can be biased because the model may already know the outcome. In-sample, Glasserman & Lin (2023) find a "distraction" effect matters even more. Lopez-Lira & Tang avoid this by testing on post-cutoff headlines, and they find effects strongest in small stocks and weakening over time. Not designed for numeric price series | Not now. Maybe later for news, with point-in-time models only |
| "Complex" over-parameterised models | Kelly, Malamud & Zhou (JF 2024) "Virtue of Complexity" | **Disputed.** Nagel (2025, BFI WP 2025-104) argues the benefit is a mechanical artefact of ridgeless regression that reproduces volatility-timed momentum | Cautionary example: a "learned" model can rediscover a known factor |

### 3.2 Answers to your specific research questions
- **Predict outcomes or learn decisions directly?** Predict *distributions*, then decide with explicit costs. At your size, your trades do not move prices, so the problem is a **contextual bandit**: today's action does not change tomorrow's state, apart from holding a position. Full RL then adds variance and a simulator you would have to trust, without adding information. Direct optimisation of a cost-aware utility is a legitimate *variant*, tested in E05 against predict-then-decide.
- **Self-supervised learning without labels?** Worth one controlled test (E04): does masked-reconstruction pretraining improve out-of-sample IC versus training from scratch at equal compute? Prior expectation: small or no gain, because the target already comes free (future returns are self-labelled).
- **Objective: accuracy, profit or risk-adjusted?** Train on **proper scoring rules** (quantile/pinball loss or Gaussian NLL), which reward calibrated uncertainty. *Select* models on **rank IC and net-of-cost utility**. Directional accuracy is a poor objective, because it ignores magnitude and costs.
- **Pretrained vs from scratch?** No credible evidence that general-purpose pretrained time-series models help on equity *returns*. Train a small model from scratch. Use Chronos/Kronos zero-shot only as a benchmark.
- **Classical vs neural?** For this data size, expect ridge and LightGBM to be within noise of any neural model. The neural model has to *show* that it learns something more (§7).
- **Recent developments that change the picture?** Foundation models and LLMs change the *tooling*, not the economics. The two things that matter most for this project are older: purged walk-forward evaluation and multiple-testing control.

---

## 4. Data assessment

### 4.1 What the existing dataset can and cannot support
**Can:** multi-horizon intraday returns, realised volatility, cross-asset co-movement and lead-lag (sector ETFs vs constituents, SPY/QQQ vs single stocks), time-of-day effects, opening-gap behaviour, and relative activity from volume.

**Cannot:** realistic spreads or slippage (no quotes), order-flow imbalance (no trades or book), anything news- or earnings-driven (no news, fundamentals or event calendar), and broad cross-sectional learning (30 names, about half of them correlated ETFs). The **effective breadth** is closer to ~8–12 independent bets than 30.

### 4.2 Missing information, ranked by expected value per dollar
1. **Corporate actions** (splits, dividends). *Required.* Splits are detectable in the data. Dividend dates come from issuer or exchange notices, which are free.
2. **Event calendar**: FOMC, CPI, NFP dates (Fed/BLS, free) and earnings dates. These are where intraday volatility jumps. A model that knows *when* it lacks information should know about these.
3. **Quote data (BBO) sample** to calibrate the cost model. This is cheap if purchased for a few days only. It tells us the *true* spread per symbol and time of day, which decides whether any edge survives.
4. **VIX and Treasury yields** (Cboe and FRED, free daily history): regime context.
5. **A broader daily universe** (hundreds of stocks). This is the main lever for *breadth*. The fundamental law of active management says information ratio ≈ IC × √breadth. Free sources often have survivorship bias and unclear licences, so we need care here.
6. Index futures (ES/NQ, nearly 24h price discovery), trades/order-book data, news. **Not recommended yet.** These are expensive, or only useful at latencies you cannot exploit.

### 4.3 Horizon evidence from your data (verified, development period only)
Non-overlapping regular-session log returns; median across the 30 symbols (`scripts/horizon_cost_diagnostic.py`):

| Horizon | σ (bp) | E\|r\| (bp) | lag-1 autocorr | Accuracy to break even, 2 bp round trip | …5 bp round trip |
|---|---|---|---|---|---|
| 1 min | 5.6 | 3.7 | −0.007 | **77.3%** | impossible (>100%) |
| 5 min | 12.4 | 8.2 | −0.006 | 62.2% | 80.4% |
| 15 min | 21.7 | 14.4 | −0.020 | 57.0% | 67.4% |
| 30 min | 30.4 | 20.5 | +0.006 | 54.9% | 62.2% |
| 60 min | 42.7 | 29.1 | +0.015 | 53.4% | 58.6% |
| 120 min | 61.0 | 42.1 | +0.025 | 52.4% | 55.9% |
| Open→close | 109.9 | 81.3 | −0.093 | 51.2% | 53.1% |

(p* = 0.5 + c / (2·E|r|) for a pure sign-trader. This is a crude bound, but it shows the shape.)

**Conclusion:** horizons under 15 minutes are effectively ruled out for a retail system. Plausible candidates are **30 minutes to one trading session**, plus **multi-day swing** as a second track. The −0.09 daily autocorrelation is interesting, but it is a single descriptive number over correlated assets, not a finding. It was not selected from multiple tests and must not be treated as a discovery.

### 4.4 Recommendation on data purchases
**Buy nothing now.** Proposed later, *only with your approval* and once E01 shows a horizon with signal:
- **Step A (cost validation, small):** a few days of EQUS.MINI `bbo-1m` (or similar) for the 30 symbols, to measure real spreads. I will quote the exact cost from Databento's pricing before asking. I have not checked your remaining credit balance; that needs your account login, so I need you to read it off the portal.
- **Step B (breadth, only if A and E01 justify it):** daily bars for a few hundred liquid US stocks, including delisted names, to test whether breadth increases measured IC. Spend only if a small pilot (e.g. 50 names) shows a better IC × √breadth.

Licensing: Databento historical data is for your internal use. Do not redistribute raw data in a public GitHub repo. `.gitignore` already excludes it.

---

## 5. Ranked shortlist for experimental investigation

| Rank | Approach | Why it is worth testing | What would kill it |
|---|---|---|---|
| 1 | **Baselines + ridge + LightGBM on generic multi-scale inputs** | Sets the bar. Cheap. Answers "is there any signal?" | — (always run) |
| 2 | **Cross-asset neural forecaster** (per-asset temporal encoder → cross-asset attention → multi-horizon quantile heads), predict-then-decide | Your single-model vision in its most defensible form. Learns relationships between assets instead of having them hard-coded | Fails to beat #1 out of sample on rank IC with overlapping CIs → simpler model wins |
| 3 | **Zero-shot TSFM benchmark** (Chronos-Bolt-small, Kronos-small) | Cheap test of "does pretraining on general or financial series transfer?" | Expected to lose to #1. Keep only if it wins |
| 4 | **Self-supervised pretraining** of #2's encoder | Tests "learning without labels" | No IC gain at equal compute |
| 5 | **Direct utility (cost-aware Sharpe) training** of #2 | Tests "learn decisions directly" | Worse or noisier than predict-then-decide |
| 6 | **Daily swing track with a broader universe** | Breadth is the strongest lever in the literature | Data cost or licensing; no IC gain |

## 6. Approaches judged less suitable (and why)
- **Deep RL agents (DQN, PPO, SAC):** sample-inefficient, unstable, and dependent on a simulator. With no market impact, RL brings no information advantage over supervised or bandit learning. The literature is full of in-sample results. *Revisit only if execution and market impact ever become part of the problem.*
- **LLM agent traders:** look-ahead and distraction risks unless tested strictly after the model's knowledge cutoff (Glasserman & Lin, 2023); non-reproducible, slow, and not built for numeric series.
- **Order-book deep models:** need data and latency you don't have.
- **Large Transformers trained from scratch:** too few independent observations. Large models memorise noise.
- **Genetic programming or automated "alpha mining":** a multiple-testing machine. The deflated Sharpe ratio would correctly discount almost any result to nothing.
- **Hand-coded indicator libraries (RSI, MACD, …):** you asked to avoid these, and inputs will be raw multi-scale returns, volatility, volume, time and cross-asset context. Note that a "learned" model can still rediscover simple factors (momentum, reversal). We will *test* for that explicitly by regressing model signals on simple factor returns.

---

## 7. Evaluation framework

### 7.1 Data hygiene
- Timestamps are in UTC. Sessions use the America/New_York calendar. A feature at minute *t* uses only bars with `ts_event ≤ t`. Note: Databento OHLCV bars are labelled with the bar **start**, so a 1-minute bar stamped 10:00 is only known at 10:01. **Decisions use information available at 10:01**, and the test suite will enforce this.
- Split-adjust using a corporate-actions table. Dividends are applied to total-return labels.
- Missing minutes are marked as missing, never silently forward-filled into labels. Forward-filled prices are allowed for features, with a staleness feature.

### 7.2 Splitting
- **Walk-forward, expanding window**, monthly re-fit. Initial training of about 250 sessions. Validation is the last 20% of each training window, for early stopping and hyperparameters.
- **Purging and embargo** (López de Prado, 2018, *Advances in Financial ML*, ch. 7): remove training labels that overlap the test window, plus a 1-session embargo.
- The **holdout is evaluated exactly once**, on one pre-registered final configuration, after you approve unlocking it.

### 7.3 Metrics
*Predictive:* per-timestamp cross-sectional **rank IC** (Spearman) and time-series IC; **OOS R² vs the zero forecast** (Campbell & Thompson, 2008); Clark-West (2007) test for nested models; pinball loss and calibration (PIT coverage) for quantiles.
*Economic, after costs:* net return, annualised Sharpe with HAC/Lo (2002) standard errors, **break-even cost per trade**, max drawdown, turnover, exposure, hit rate × payoff, and performance split by volatility regime and time of day.
*Baselines everyone must beat:* cash; buy-and-hold SPY; equal-weight hold; simple reversal and momentum rules; ridge; LightGBM.

### 7.4 Uncertainty and multiple testing
- **Stationary block bootstrap** (Politis & Romano, 1994) over sessions for every CI. Observations within a day are not independent. The effective sample size is closer to the number of sessions than to the number of minutes.
- **Trial registry:** every configuration ever evaluated is logged in `docs/experiments/TRIALS.csv`. Deflated Sharpe ratio (Bailey & López de Prado, 2014) uses the true trial count. Probability of backtest overfitting via CSCV (Bailey et al., 2017). White's Reality Check / Hansen's SPA test (2000/2005) compare the best model against the full set of baselines.
- **Power, stated up front:** SE(annual Sharpe) ≈ √(1/years). Development is ~3.25 years (±0.55). The holdout is ~0.36 years (±1.7). Six months of paper trading is ±1.4. *A Sharpe of 1 cannot be confirmed by any of them alone.* The holdout and paper trading are **falsification tests** (does it collapse?), not proofs.

### 7.5 Software verification (planned)
Oracle tests on hand-computed toy series (returns, labels, P&L, costs); **property-based tests** (Hypothesis) for invariants, e.g. feature(t) is unchanged when data after t is perturbed; **metamorphic tests** (scaling prices by k leaves returns unchanged; a split adjustment leaves returns unchanged; permuting asset order permutes outputs); a **leakage canary** (plant a future-label column and assert the pipeline rejects it, and that a model given shuffled labels scores IC≈0); **fault injection** (dropped bars, duplicate bars, DST days, early closes); **mutation testing** (mutmut) on the label and accounting modules.

---

## 8. Recommended first experiment — E01 "Does a signal exist, and at what horizon?"
- **Question:** using only lagged price and volume information from all 30 assets, is there out-of-sample predictability in forward returns at horizons {15, 30, 60, 120 min, to-close}, and how large is it relative to plausible costs?
- **Hypothesis H1:** at least one horizon shows a mean rank IC > 0 with a 95% block-bootstrap CI excluding 0, after Holm correction across horizons and model families. **H0:** no horizon does. *My prior: about 50% for H1, with any effect small (IC < 0.03) and concentrated in market-relative (residual) returns.*
- **Models (same inputs for all):** zero; reversal rule; momentum rule; ridge; LightGBM (fixed small hyperparameter grid, chosen on inner validation only).
- **Inputs:** for every asset, log returns over 1/5/15/30/60 min and since open; overnight gap; realised volatility (15/60 min); relative volume; minute of day; day of week; the same features for SPY/QQQ as market context.
- **Targets:** raw forward return and SPY-beta-residual return.
- **Success:** H1 holds *and* the best model's break-even cost exceeds 2× the assumed retail cost (≥4 bp round trip) at that horizon. **Failure:** no horizon passes → the intraday-direction track is deprioritised and we go to the volatility-forecasting and daily tracks.
- **Biases addressed:** look-ahead (bar-start timestamps), split jumps (overnight returns excluded until adjusted), overlapping labels (non-overlapping evaluation grid plus purging), selection (fixed pre-registered grid, every trial logged).
- **Estimated compute:** a few CPU-hours on your Mac.

## 9. Phased roadmap
| Phase | Content | Gate to proceed |
|---|---|---|
| **P0 (1–2 wk)** | Data layer: split/dividend adjustment, session calendar, event calendar, feature and label modules, full test suite, experiment tracking (MLflow local or plain CSV/JSON plus git hash) | Tests pass, including leakage canaries |
| **P1 (1–2 wk)** | E01 baselines and signal existence | H1 passes for some horizon, *or* pivot to the volatility/daily tracks |
| **P2 (2–4 wk)** | E02 cross-asset neural forecaster vs P1 best; E03 TSFM zero-shot benchmark | Neural model beats LightGBM IC with a non-overlapping CI, or we adopt the simpler model |
| **P3 (2–3 wk)** | E04 self-supervised pretraining; E05 direct utility objective; cost model calibrated with BBO sample (needs approval) | Net-of-cost walk-forward Sharpe CI lower bound > 0 and DSR > 0.95 |
| **P4** | **Holdout unlock (your approval)** — one shot | No collapse: IC sign retained, drawdown within pre-set limits |
| **P5 (≥3 months)** | Autonomous paper trading with an independent risk engine (your approval) | Live IC and slippage consistent with backtest |

## 10. Compute and cost
- **Your Mac:** Intel i7-9750H, 6 cores, 16 GB RAM, **no usable GPU**. Fine for P0–P1 and for small neural models (≤ ~1–2M parameters) on CPU.
- **Free GPU:** Google Colab free tier (T4, session limits) or Kaggle (~30 GPU-hours/week). Enough for P2–P3.
- **Money:** **$0 required** to reach the P2 decision. Optional: a BBO sample for cost calibration (estimate tens of dollars or less; I'll get a quote first) and, conditionally, broader daily data.
- **Paper trading:** Alpaca's paper-only accounts reportedly need just an email, and are available outside the US. However, forum reports say **Alpaca market-data subscriptions are not offered to Canadian residents**, so free real-time data access must be verified. IBKR Canada paper accounts are an alternative, though IBKR typically requires opening a live account first. *Needs verification closer to P5.*

## 11. Success, failure and stopping criteria
- **Global stop:** if after **E01–E03** (≈ 6 weeks of effort) no model beats the best simple baseline in out-of-sample rank IC at any horizon with a CI excluding zero, we **stop chasing direction prediction**. We then write up the negative result and choose between (a) the volatility/risk forecasting track, where predictability is well documented, (b) the daily breadth track, or (c) ending the project.
- **Architecture stop:** each new architecture gets **one pre-registered run plus at most one pre-registered revision**. If it doesn't beat the incumbent beyond the CI, it is archived and not tuned further.
- **Economic stop:** if the walk-forward net-of-cost Sharpe CI lower bound stays ≤ 0 under calibrated costs, **paper trading does not start**.
- **Paper-trading kill switch (independent of the model):** max daily loss, max drawdown, max gross exposure, max orders/min, data-staleness halt, and a position-reconciliation mismatch halt.

## 12. Things you may not have considered
1. **Hindsight in the universe.** NVDA, META and the like were picked knowing they would become 2026 mega-caps. Long-biased models will look good partly for that reason. Mitigation: evaluate market-relative returns and compare against buy-and-hold.
2. **One regime.** There is no bear market in the training data. Any "regime detection" is learned from two or three short shock episodes.
3. **The holdout is small.** At ±1.7 Sharpe SE it is a smoke test, not a verdict. Consider extending it by *waiting*: data arriving after 2026-11-13 is a naturally clean, truly prospective test set.
4. **Volatility is far more predictable than direction.** A model that forecasts risk well can still drive useful decisions (position sizing, when *not* to trade), and that fits your "recognise when it lacks information" goal.
5. **"Doing nothing" is strong.** Buy-and-hold SPY over 2023–2026 earned a lot. An active system has to beat it after costs *and* taxes. In Canada, frequent trading may be taxed as business income; ask an accountant before real money is ever involved.
6. **US day-trading rules and broker constraints** (pattern-day-trader rules, short-selling availability, after-hours liquidity) affect what can actually be executed. Verify the current rules before P5.
7. **Your largest realistic payoff** is a rigorous, reproducible research platform and a credible write-up. That is valuable for a CS/AI student regardless of the trading outcome.

---

## Sources
Peer-reviewed / books
- Gu, Kelly & Xiu (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies* 33(5):2223–2273.
- Avramov, Cheng & Metzker (2023). Machine Learning vs. Economic Restrictions: Evidence from Stock Return Predictability. *Management Science* 69(5).
- Kelly, Malamud & Zhou (2024). The Virtue of Complexity in Return Prediction. *J. Finance* 79(1) — https://econpapers.repec.org/RePEc:bla:jfinan:v:79:y:2024:i:1:p:459-503
- Nagel (2025). Seemingly Virtuous Complexity in Return Prediction. BFI WP 2025-104 — https://bfi.uchicago.edu/wp-content/uploads/2025/08/BFI_WP_2025-104.pdf
- Jiang, Kelly & Xiu (2023). (Re-)Imag(in)ing Price Trends. *J. Finance*.
- McLean & Pontiff (2016). Does Academic Research Destroy Stock Return Predictability? *J. Finance*.
- Hou, Xue & Zhang (2020). Replicating Anomalies. *RFS*.
- Harvey, Liu & Zhu (2016). …and the Cross-Section of Expected Returns. *RFS*.
- Novy-Marx & Velikov (2016). A Taxonomy of Anomalies and Their Trading Costs. *RFS*.
- Chordia, Roll & Subrahmanyam (2005). Evidence on the speed of convergence to market efficiency. *JFE*.
- Cont (2001). Empirical properties of asset returns: stylized facts. *Quantitative Finance*.
- Lo (2004). The Adaptive Markets Hypothesis. *J. Portfolio Management*. · Lo (2002). The Statistics of Sharpe Ratios. *FAJ*.
- Barber, Lee, Liu & Odean (2014). The cross-section of speculator skill: Evidence from day trading. *J. Financial Markets*.
- Bailey & López de Prado (2014). The Deflated Sharpe Ratio. *JPM*. · Bailey, Borwein, López de Prado & Zhu (2017). The Probability of Backtest Overfitting. *J. Computational Finance*.
- López de Prado (2018). *Advances in Financial Machine Learning*. Wiley.
- Arnott, Harvey & Markowitz (2019). A Backtesting Protocol in the Era of Machine Learning. *J. Financial Data Science*.
- Politis & Romano (1994). The Stationary Bootstrap. *JASA*. · White (2000). A Reality Check for Data Snooping. *Econometrica*. · Hansen (2005). A Test for Superior Predictive Ability. *JBES*.
- Campbell & Thompson (2008). *RFS*. · Clark & West (2007). *J. Econometrics*.
- Moody & Saffell (2001). Learning to trade via direct reinforcement. *IEEE Trans. Neural Networks*.
- Zhang, Zohren & Roberts (2019). DeepLOB. *IEEE Trans. Signal Processing*. · Sirignano & Cont (2019). Universal features of price formation. *Quantitative Finance*.
- Zeng et al. (2023). Are Transformers Effective for Time Series Forecasting? *AAAI*.
- Grinsztajn, Oyallon & Varoquaux (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS D&B*.
- Nie et al. (2023). A Time Series is Worth 64 Words (PatchTST). *ICLR*.
- Ansari et al. (2024). Chronos. *TMLR*. · Das et al. (2024). A decoder-only foundation model for time-series forecasting (TimesFM). *ICML*.
- Shi et al. (2026). Kronos: A Foundation Model for the Language of Financial Markets. *AAAI* — https://arxiv.org/abs/2508.02739 (results are the authors' claims; not independently verified)
- Makridakis et al. (2025). The M6 forecasting competition: Bridging the gap between forecasting and investment decisions. *IJF* 41(4):1315–1354 — https://ideas.repec.org/a/eee/intfor/v41y2025i4p1315-1354.html (preprint arXiv:2310.13357)

Preprints / working papers (not peer-reviewed; treat as preliminary)
- Rahimikia, Ni & Wang (2025). Re(Visiting) Time Series Foundation Models in Finance — https://arxiv.org/abs/2511.18578
- Noguer i Alonso & Franklin (2026). Pretrained Time-Series Foundation Models for Financial Return Forecasting — https://arxiv.org/abs/2606.27100
- Preregistered TSFM index-futures evaluation (2026) — https://arxiv.org/abs/2611.12141
- Staněk (2024). M6 Investment Challenge: The Role of Luck and Strategic Considerations — https://arxiv.org/abs/2412.04490
- Glasserman & Lin (2023). Assessing Look-Ahead Bias in Stock Return Predictions Generated by GPT Sentiment Analysis. arXiv:2309.17322.
- Lopez-Lira & Tang (2023). Can ChatGPT Forecast Stock Price Movements? arXiv:2304.07619.
- Chague, De-Losso & Giovannetti (2020). Day Trading for a Living? FGV EESP working paper 525 / SSRN 3423101.

Official documentation
- Databento EQUS.MINI — https://databento.com/docs/datasets/equs-mini · announcement — https://databento.com/blog/databento-us-equities-mini-now-available
- Alpaca paper trading — https://docs.alpaca.markets/us/v1.4.2/docs/paper-trading · Canada data availability (forum, unofficial) — https://forum.alpaca.markets/t/is-the-market-data-subscription-available-in-canada/19519

*Citation note (updated 2026-12-05):* an independent verification pass checked 14 references against publisher, SSRN, arXiv or RePEc pages, and the corrections above were applied. It found errors in the GKX, Glasserman & Lin / Lopez-Lira & Tang, McLean & Pontiff, Chordia et al. and Chague et al. entries. **Still UNVERIFIED** (cited from my knowledge, not yet checked): Hou-Xue-Zhang, Novy-Marx & Velikov, Harvey-Liu-Zhu, Cont, Lo (2002, 2004), Bailey et al., Kelly-Malamud-Zhou, Nagel, Jiang-Kelly-Xiu, Chronos, TimesFM, Kronos, DeepLOB, Sirignano & Cont, arXiv:2611.12141, and the M5 claim.
