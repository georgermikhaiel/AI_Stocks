"""Build data/events/dividends.csv from the validated, event-only downloads made by fetch.sh/validate.py/trim.py.

Sources (free, public; fetched 2026-12-07 UTC):
  - Yahoo Finance chart API, events=div|split, period capped at 2026-07-10 00:00 New York (first holdout session).
    Amounts are on the latest share basis (split-adjusted), rounded to 3 decimals. Price bars are discarded
    by validate.py and never saved.
  - Nasdaq dividend-history API (Nasdaq-listed symbols only). Amounts as declared (pre-split basis), exact.
    Rows with ex-date >= 2026-07-10 are dropped by trim.py.

Rules: development window only (2023-04-03 .. 2026-07-09). Where Nasdaq covers a symbol, its exact amount is used
(divided by later split ratios) and Yahoo must agree on every ex-date and to within Yahoo's 3-decimal rounding;
otherwise Yahoo is the single source. Multiple distributions on one ex-date are summed.

  .venv/bin/python scripts/corporate_actions/build_dividend_table.py RAW_DIR
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from pathlib import Path

from aistocks import config
from aistocks.corporate_actions import SPLITS

START, END = dt.date(2023, 4, 3), dt.date(2026, 7, 9)


def later_split_factor(sym: str, d: dt.date) -> float:
    f = 1.0
    for s in SPLITS:
        if s.symbol == sym and d < s.ex_date:
            f *= s.ratio
    return f


def main(raw: Path):
    out, problems = [], []
    for sym in config.SYMBOLS:
        y = json.loads((raw / "yahoo_events" / f"{sym}.json").read_text())
        yd = {dt.date.fromisoformat(r["ex_date"]): float(r["amount"]) for r in y["dividends"]}
        yd = {d: a for d, a in yd.items() if START <= d <= END}
        npath = raw / "nasdaq_events" / f"{sym}.json"
        nd = None
        if npath.exists():
            nd = {}
            for r in json.loads(npath.read_text())["rows"]:
                d = dt.datetime.strptime(r["exOrEffDate"], "%m/%d/%Y").date()
                if START <= d <= END:
                    nd[d] = nd.get(d, 0.0) + float(r["amount"].replace("$", "").replace(",", ""))
            if set(nd) != set(yd):
                problems.append(f"{sym}: ex-date sets differ")
        for d in sorted(set(yd) | set(nd or {})):
            f = later_split_factor(sym, d)
            if nd is not None and d in nd:
                raw_amt, src = nd[d], "nasdaq+yahoo" if d in yd else "nasdaq"
                adj = raw_amt / f
                if d in yd and abs(adj - yd[d]) > 0.0005 + 1e-9:
                    problems.append(f"{sym} {d}: nasdaq {adj:.5f} vs yahoo {yd[d]:.5f}")
            else:
                adj, src = yd[d], "yahoo"
                raw_amt = adj * f
            out.append({"symbol": sym, "ex_date": d.isoformat(), "amount_adj": f"{adj:.6f}",
                        "amount_declared": f"{raw_amt:.6f}", "later_split_factor": f"{f:g}", "source": src})
    if problems:
        raise SystemExit("cross-source problems:\n" + "\n".join(problems))
    path = config.ROOT / "data/events/dividends.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print(f"wrote {path}: {len(out)} ex-dates, {len({r['symbol'] for r in out})} paying symbols")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
