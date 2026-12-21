"""Price (not buy) Databento EQUS.MINI ohlcv-1m for the 30 project symbols after the holdout. Standard library only.

Run yourself, outside the Claude Code sandbox, with your key in the environment (never paste it into a chat):
  ! DATABENTO_API_KEY=... .venv/bin/python scripts/forward/databento_cost_quote.py

Calls Databento's metadata endpoints get_cost and get_billable_size, which quote a query without downloading data.
If an endpoint answers with an error, read the message; the portal's query builder shows the same quote.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

SYMBOLS = ("SPY,QQQ,IWM,DIA,EEM,XLF,XLK,XLE,XLV,XLI,XLP,XLY,XLU,XLB,XLRE,AAPL,MSFT,AMZN,GOOG,META,NVDA,TSLA,JPM,BAC,"
           "WMT,COST,UNH,JNJ,XOM,CVX")
BASE = "https://hist.databento.com/v0/metadata."


def call(endpoint: str, key: str, start: str, end: str):
    q = urllib.parse.urlencode({"dataset": "EQUS.MINI", "symbols": SYMBOLS, "schema": "ohlcv-1m", "stype_in": "raw_symbol",
                                "start": start, "end": end})
    req = urllib.request.Request(f"{BASE}{endpoint}?{q}")
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{key}:".encode()).decode())
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"


def main():
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        sys.exit("set DATABENTO_API_KEY in the environment for this one command")
    today = dt.date.today().isoformat()
    for label, start, end in (("2026-11-16 to today", "2026-11-16", today),
                              ("one typical month (May 2026, development period, for scale)", "2026-05-01",
                               "2026-06-01")):
        cost = call("get_cost", key, start, end)
        size = call("get_billable_size", key, start, end)
        mb = f"{size / 1e6:.1f} MB" if isinstance(size, (int, float)) else size
        usd = f"${cost:.2f}" if isinstance(cost, (int, float)) else cost
        print(f"{label}: cost {usd}, billable size {mb}")


if __name__ == "__main__":
    main()
