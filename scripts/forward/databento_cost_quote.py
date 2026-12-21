"""Price (not buy) Databento EQUS.MINI ohlcv-1m for the 30 project symbols after the holdout, and report how current
the data is. Standard library only.

Run yourself, outside the Claude Code sandbox, with your key in the environment (never paste it into a chat):
  ! DATABENTO_API_KEY=... .venv/bin/python scripts/forward/databento_cost_quote.py

Calls Databento's metadata endpoints (nothing is downloaded or billed for data):
  get_cost / get_billable_size   price and size of the historical bars from 2026-11-16 to the last full session
  get_dataset_range              the latest time the dataset covers
  get_dataset_condition          per-day condition (available / degraded / pending / missing) and last_modified_date
                                 for the last 10 days: shows how soon after a session its bars are complete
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


def get(endpoint: str, key: str, params: dict):
    req = urllib.request.Request(f"{BASE}{endpoint}?{urllib.parse.urlencode(params)}")
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{key}:".encode()).decode())
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"


def call(endpoint: str, key: str, start: str, end: str):
    return get(endpoint, key, {"dataset": "EQUS.MINI", "symbols": SYMBOLS, "schema": "ohlcv-1m",
                               "stype_in": "raw_symbol", "start": start, "end": end})


def main():
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        sys.exit("set DATABENTO_API_KEY in the environment for this one command")
    today = dt.date.today()
    # end is exclusive; whole UTC dates are on 10-minute boundaries. End = today 00:00 UTC (previous days only).
    for label, start, end in (("2026-11-16 to yesterday (Phase 0 history)", "2026-11-16", today.isoformat()),
                              ("one typical month (May 2026, for scale)", "2026-05-01", "2026-06-01")):
        cost = call("get_cost", key, start, end)
        size = call("get_billable_size", key, start, end)
        mb = f"{size / 1e6:.1f} MB" if isinstance(size, (int, float)) else size
        usd = f"${cost:.2f}" if isinstance(cost, (int, float)) else cost
        print(f"{label}: cost {usd}, billable size {mb}")
    print("dataset range:", json.dumps(get("get_dataset_range", key, {"dataset": "EQUS.MINI"})))
    cond = get("get_dataset_condition", key, {"dataset": "EQUS.MINI",
                                              "start_date": (today - dt.timedelta(days=14)).isoformat()})
    print(f"condition by day (now {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC):")
    if isinstance(cond, list):
        for c in cond:
            print(f"  {c.get('date')}: {c.get('condition')}, last modified {c.get('last_modified_date')}")
    else:
        print(" ", cond)
    print("Read: a session whose condition is 'available' with last_modified on the same evening means its bars are")
    print("complete before the next morning. Whether data under 24 hours old may be fetched on usage-based access")
    print("(no subscription) is a licensing question for Databento support; see F01 section 5.")


if __name__ == "__main__":
    main()
