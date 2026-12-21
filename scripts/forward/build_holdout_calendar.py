"""H01 input: earnings sessions in the holdout window, from SEC 8-K item 2.02 filing times. CALENDAR ONLY: no price or
bar data is read, and data/holdout_locked/ is not touched.

  .venv/bin/python scripts/forward/build_holdout_calendar.py

Same rule as scripts/corporate_actions/build_earnings_table.py (the hindsight calendar used in E03/E04), applied to
filings from 2026-04-01 on (enough history for the day-of-quarter rule). XOM is read under both CIKs: its filings move to
the new holding-company registrant (CIK 2115436) in 2026. Writes data/events/earnings_holdout_calendar.csv.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
import urllib.request
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "corporate_actions"))
import build_earnings_table as bet  # noqa: E402
from aistocks import calendar, config  # noqa: E402

UA = {"User-Agent": "AIStocksResearch maskethemaskboi@gmail.com"}
CIKS = {"AAPL": [320193], "MSFT": [789019], "AMZN": [1018724], "GOOG": [1652044], "META": [1326801], "NVDA": [1045810],
        "TSLA": [1318605], "JPM": [19617], "BAC": [70858], "WMT": [104169], "COST": [909832], "UNH": [731766],
        "JNJ": [200406], "XOM": [34088, 2115436], "CVX": [93410]}
FROM = dt.date(2026, 4, 1)
HOLDOUT_LAST = dt.date(2026, 11, 13)
OUT = ROOT / "data/events/earnings_holdout_calendar.csv"


def main():
    rows = []
    for sym, ciks in CIKS.items():
        for c in ciks:
            req = urllib.request.Request(f"https://data.sec.gov/submissions/CIK{c:010d}.json", headers=UA)
            d = json.load(urllib.request.urlopen(req, timeout=30))["filings"]["recent"]
            time.sleep(0.25)
            for f, it, acc, an in zip(d["form"], d["items"], d["acceptanceDateTime"], d["accessionNumber"]):
                et = bet.to_et(acc)
                if f.startswith("8-K") and "2.02" in it.split(",") and et.date() >= FROM:
                    rows.append({"symbol": sym, "et": et, "accession": an})
    df = pl.DataFrame(rows)
    kept, excl = bet.select_quarterly(df.select("symbol", "et"))
    kept = kept.join(df, on=["symbol", "et"], how="left")
    sessions = calendar.sessions(FROM, HOLDOUT_LAST + dt.timedelta(days=10))
    kept = kept.with_columns(pl.col("et").map_elements(lambda t: bet.to_session(t, sessions), return_dtype=pl.Date)
                             .alias("session"))
    h = kept.filter((pl.col("session") >= config.HOLDOUT_FIRST_SESSION) & (pl.col("session") <= HOLDOUT_LAST))
    h = h.sort("session", "symbol")
    h.select("symbol", pl.col("session").cast(pl.Utf8), pl.col("et").dt.strftime("%Y-%m-%d %H:%M").alias("accepted_et"),
             "accession").write_csv(OUT)
    print(f"{h.height} holdout earnings events, {h['symbol'].n_unique()} stocks, {h['session'].n_unique()} sessions -> {OUT}")


if __name__ == "__main__":
    main()
