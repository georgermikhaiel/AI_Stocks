"""E03 prerequisite 2, offline step: data/events/earnings_8k_raw.csv -> data/events/earnings.csv (symbol, session, ...).

1. Acceptance times are UTC (checked: AAPL's 16:30 ET releases read 21:30Z in winter, 20:30Z in summer); converted to ET.
2. Only the scheduled quarterly results release is kept, because e03 treats the flag for session d+1 as known at
   decision d, which holds only for pre-announced dates. Rule, fixed before any E03 model is fitted:
   - drop filings in the first 7 days of a calendar quarter (no company here reports a quarter's results that fast;
     these are delivery reports and early updates);
   - per company, compute the median day-of-quarter of the remaining filings; within each (company, calendar quarter)
     keep the one filing closest to that median (other filings that quarter are one-off updates). A distance cap was
     tried and dropped: it wrongly excluded Costco's annual results, which come late in its 16-week fiscal Q4.
3. Session = the first regular session whose trading reflects the announcement: the filing's ET date if that date is a
   session and the filing came before that session's close, otherwise the next session.
4. Holdout guard: sessions on or after config.HOLDOUT_FIRST_SESSION are dropped.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from aistocks import calendar, config  # noqa: E402

RAW = ROOT / "data/events/earnings_8k_raw.csv"
OUT = ROOT / "data/events/earnings.csv"
MIN_DAY_OF_QUARTER = 7
NY = ZoneInfo(config.TZ)


def to_et(acceptance_raw: str) -> dt.datetime:
    return dt.datetime.fromisoformat(acceptance_raw.replace("Z", "+00:00")).astimezone(NY)


def quarter_start(d: dt.date) -> dt.date:
    return dt.date(d.year, 3 * ((d.month - 1) // 3) + 1, 1)


def select_quarterly(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """df: symbol, et (datetime). Returns (kept, excluded-with-reason)."""
    rows = df.to_dicts()
    for r in rows:
        r["qstart"] = quarter_start(r["et"].date())
        r["doq"] = (r["et"].date() - r["qstart"]).days
    kept, excl = [], []
    for sym in sorted({r["symbol"] for r in rows}):
        rs = [r for r in rows if r["symbol"] == sym]
        early = [r for r in rs if r["doq"] < MIN_DAY_OF_QUARTER]
        excl += [{**r, "reason": "first week of quarter"} for r in early]
        rs = [r for r in rs if r["doq"] >= MIN_DAY_OF_QUARTER]
        med = float(np.median([r["doq"] for r in rs]))
        for q in sorted({r["qstart"] for r in rs}):
            grp = sorted((r for r in rs if r["qstart"] == q), key=lambda r: abs(r["doq"] - med))
            kept.append(grp[0])
            excl += [{**r, "reason": "second filing in quarter"} for r in grp[1:]]
    cols = ["symbol", "et", "doq"]
    return (pl.DataFrame([{k: r[k] for k in cols} for r in kept]),
            pl.DataFrame([{**{k: r[k] for k in cols}, "reason": r["reason"]} for r in excl]))


def to_session(et: dt.datetime, sessions: list) -> dt.date | None:
    for s in sessions:
        if s.date < et.date():
            continue
        if s.date > et.date():
            return s.date
        if et.hour * 60 + et.minute < s.close_min:
            return s.date
    return None


def main():
    raw = pl.read_csv(RAW, infer_schema_length=0)
    raw = raw.with_columns(pl.col("acceptance_raw").map_elements(to_et, return_dtype=pl.Datetime("us", config.TZ)).alias("et"))
    kept, excl = select_quarterly(raw.select("symbol", "et"))
    sessions = calendar.sessions(dt.date(2023, 1, 1), config.HOLDOUT_FIRST_SESSION + dt.timedelta(days=10))
    kept = kept.with_columns(pl.col("et").map_elements(lambda t: to_session(t, sessions), return_dtype=pl.Date).alias("session"))
    n_hold = kept.filter(pl.col("session") >= config.HOLDOUT_FIRST_SESSION).height
    kept = kept.filter(pl.col("session") < config.HOLDOUT_FIRST_SESSION).sort("symbol", "session")
    kept.select("symbol", pl.col("session").cast(pl.Utf8), pl.col("et").dt.strftime("%Y-%m-%d %H:%M").alias("accepted_et")).write_csv(OUT)
    print(f"kept {kept.height} quarterly releases ({n_hold} mapped into the holdout, dropped); "
          f"excluded {excl.height}:")
    print(kept.group_by("symbol").len().sort("symbol").to_dicts())
    for r in excl.sort("symbol", "et").iter_rows(named=True):
        print(f"  {r['symbol']:5} {r['et']:%Y-%m-%d %H:%M} ET  day {r['doq']:>2}  {r['reason']}")


if __name__ == "__main__":
    main()
