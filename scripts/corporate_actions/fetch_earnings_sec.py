"""E03 prerequisite 2, download step: 8-K filings with item 2.02 (results of operations) for the 15 single stocks,
from SEC EDGAR's public submissions API. Standard library only; it only downloads and saves.

Run outside the Claude Code sandbox (the sandbox blocks data.sec.gov):
  .venv/bin/python scripts/corporate_actions/fetch_earnings_sec.py

Writes data/events/earnings_8k_raw.csv: symbol, cik, form, items, filing_date, acceptance_raw, accession.
Holdout guard: rows filed on or after config.HOLDOUT_FIRST_SESSION are dropped before anything is written.
Mapping filing times to trading sessions is a separate offline step (build_earnings_table.py).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from aistocks import config  # noqa: E402

USER_AGENT = "AIStocksResearch maskethemaskboi@gmail.com"  # SEC asks automated clients for a contact
STOCKS = ("AAPL", "MSFT", "AMZN", "GOOG", "META", "NVDA", "TSLA", "JPM", "BAC", "WMT", "COST", "UNH", "JNJ", "XOM", "CVX")
DEV_START = dt.date(2023, 1, 1)  # a little before the first dev session, so the first event is not missed
OUT = ROOT / "data/events/earnings_8k_raw.csv"
# The SEC ticker map now resolves XOM to a new holding-company filer (CIK 2115436, "ExxonMobil Holdings Corp"); the
# development-period filings are under the original registrant.
CIK_OVERRIDE = {"XOM": 34088}


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    time.sleep(0.25)  # SEC fair-access limit is 10 requests/second
    return data


def rows_from(block: dict):
    keys = ("form", "items", "filingDate", "acceptanceDateTime", "accessionNumber")
    for vals in zip(*(block.get(k, []) for k in keys)):
        yield dict(zip(keys, vals))


def main():
    tickers = get_json("https://www.sec.gov/files/company_tickers.json")
    cik = {v["ticker"]: int(v["cik_str"]) for v in tickers.values()}
    cik.update(CIK_OVERRIDE)
    missing = [s for s in STOCKS if s not in cik]
    if missing:
        sys.exit(f"tickers not found in SEC map: {missing}")
    out, dropped_holdout = [], 0
    for sym in STOCKS:
        sub = get_json(f"https://data.sec.gov/submissions/CIK{cik[sym]:010d}.json")
        blocks = [sub["filings"]["recent"]]
        for f in sub["filings"].get("files", []):  # older filings live in extra pages
            if f.get("filingTo", "9999") >= DEV_START.isoformat():
                blocks.append(get_json(f"https://data.sec.gov/submissions/{f['name']}"))
        n = 0
        for b in blocks:
            for r in rows_from(b):
                if not r["form"].startswith("8-K") or "2.02" not in r["items"].split(","):
                    continue
                fd = dt.date.fromisoformat(r["filingDate"])
                if fd >= config.HOLDOUT_FIRST_SESSION:
                    dropped_holdout += 1
                    continue
                if fd < DEV_START:
                    continue
                out.append({"symbol": sym, "cik": cik[sym], "form": r["form"], "items": r["items"],
                            "filing_date": r["filingDate"], "acceptance_raw": r["acceptanceDateTime"],
                            "accession": r["accessionNumber"]})
                n += 1
        print(f"{sym}: {n} item-2.02 8-Ks in the development window")
    out.sort(key=lambda r: (r["symbol"], r["acceptance_raw"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {len(out)} rows to {OUT}; {dropped_holdout} holdout-period filings dropped, not saved")


if __name__ == "__main__":
    main()
