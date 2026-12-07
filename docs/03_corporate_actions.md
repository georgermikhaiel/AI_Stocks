# Corporate actions: sources, coverage and validation

*2026-12-07. Development window only (2023-04-03 … 2026-07-09). The holdout is not used; see the research log for
the contained 2026-12-07 fetch incident.*

## What the price feed contains
| Action | In the Databento EQUS.MINI 1-minute feed? | How the project handles it |
|---|---|---|
| Splits | **Not adjusted.** Raw prices jump by 1/ratio at the ex-date open | Backward adjustment to the latest share basis (`corporate_actions.adjust_splits`, 7 splits) |
| Cash dividends | **Not adjusted.** The price drops by about the dividend at the ex-date open (validated below) | Added as cash to position returns (`dividends.py`); prices are never dividend-adjusted, so there is no double count |

## Sources (free, public; fetched 2026-12-07 UTC)
| Source | Coverage of the 30 symbols | Notes |
|---|---|---|
| Yahoo Finance chart API, `events=div\|split` | All 30 returned valid JSON (HTTP 200). 28 have dividends; AMZN and TSLA have no events | Amounts are on the latest split-adjusted share basis, rounded to 3 decimals. Request capped at 2026-07-10 00:00 New York; price bars discarded, only events saved |
| Nasdaq dividend-history API | 8 symbols with data: QQQ, AAPL, MSFT, GOOG, META, NVDA, WMT, COST. AMZN and TSLA: valid "no history" reply. Other 20: "not available for Non-Nasdaq symbols" | Exact declared amounts with declaration/record/pay dates. Rows dated on or after 2026-07-10 dropped |

Per-ticker download statuses are in `docs/experiments/corporate_actions_fetch_status.txt`. The tools are in
`scripts/corporate_actions/` (`fetch.sh`, run with bash; `validate.py`; `trim.py`; `build_dividend_table.py`).

## Coverage
- **Splits:** Yahoo lists exactly the 7 splits in `SPLITS` (WMT 3:1 2024-02-26, NVDA 10:1 2024-06-10, and XLB, XLE, XLK, XLU, XLY
  2:1 2025-12-05) and none for the other symbols. This is the second source for the five ETF splits that were inferred from the data.
- **Dividends:** 380 ex-dates for 28 payers in `data/events/dividends.csv`.
  - Two sources (99 ex-dates; QQQ, AAPL, MSFT, GOOG, META, NVDA, WMT, COST): every ex-date matches. Amounts agree to within Yahoo's
    rounding (≤ $0.0005 per share). The Nasdaq amount, divided by any later split ratio, is used.
  - **One source, Yahoo (281 ex-dates):** SPY, IWM, DIA, EEM, the 10 sector ETFs, JPM, BAC, UNH, JNJ, XOM, CVX.
  - Cadence: quarterly for most, monthly for DIA, semi-annual for EEM. No unexplained gaps. GOOG and META start in 2024
    (dividend initiations). COST's $15 special (2023-12-27) is included, as are QQQ's two December 2023 distributions.

## Independent check against the price feed, and its limits
`scripts/corporate_actions/validate_dividends_against_feed.py` → `docs/experiments/dividend_feed_validation.json`.
The overnight log return into each ex-date, minus the cross-sectional median of assets without an ex-date that day,
is regressed on −(dividend / previous close).

| Events | Slope at ex-date (1 = unadjusted feed, 0 = adjusted) | Placebo ex−1 | Placebo ex+1 |
|---|---|---|---|
| All (380) | +1.15 ± 0.10 | +0.01 ± 0.12 | −0.01 ± 0.09 |
| Two-source (99) | +1.09 ± 0.36 | −0.14 ± 0.44 | +0.29 ± 0.37 |
| Single-source ETFs (202) | +1.11 ± 0.11 | +0.13 ± 0.09 | −0.15 ± 0.11 |
| Single-source stocks (79) | +1.24 ± 0.35 | −0.44 ± 0.55 | −0.14 ± 0.26 |

No symbol's mean ex-date drop differs from its mean yield by 2 SE or more. Every ex-date has a fresh previous close and a first
print within 5 minutes of the open.

**What this check establishes:**
- The feed is not dividend-adjusted, so cash must be added, and adding it does not double-count.
- In aggregate, the dates are right: a systematic one-day shift would move the slope to a placebo.

**What it cannot establish:**
1. **Individual amounts.** Per-symbol overnight noise is large relative to dividends: the SE of the mean ex-date drop
   ranges from 3 bp (DIA) to 48 bp (UNH, NVDA, META), versus mean yields of 2–112 bp. An amount error smaller than about
   2 SE is invisible. For the single-source symbols with the least power, the dividend itself is barely detectable
   (yield / SE): **XLK 0.9, UNH 1.0, XLY 1.5, IWM 2.3**. For these, the table rests essentially on Yahoo alone.
2. **Missing events.** The check tests only listed ex-dates. A distribution absent from Yahoo (e.g. an irregular or special
   payout) would not be detected, apart from the cadence check, which only catches missing *regular* payments.
3. **Individual date errors.** The placebos test a systematic ±1-day shift in aggregate, not each event.
4. **Holdout period.** No coverage was collected after 2026-07-09. A holdout evaluation would need the same fetch and checks
   for that period, done when the holdout is unlocked.

Materiality: dividends matter only for positions held overnight. A missed dividend on a symbol with a 30 bp yield
mis-states that one asset's return on one day by about 30 bp. That is noise for IC estimates, but it would bias a strategy that
systematically holds high-yield names across ex-dates.

## Entitlement rule (`src/aistocks/dividends.py`)
A position receives (long) or owes (short) the dividend iff `entry_session < ex_session <= exit_session`: it was opened
before the ex-date session and is still open at the ex-date open. A position carried into the ex-date receives it even if closed
at that open; a position opened at the ex-date open does not. Intraday positions never qualify. Tests: `tests/test_dividends.py`
(20 tests, including a property test that chained positions receive each dividend exactly once; two off-by-one
mutations of the rule each fail 5 tests).
