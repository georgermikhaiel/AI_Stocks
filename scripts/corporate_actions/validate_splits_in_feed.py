"""How does the feed handle splits? Development data only. Run before building daily bars.

For each split in SPLITS, on the raw (unadjusted) feed:
  - overnight log gap from the last regular close before the ex-date to the first regular open on the ex-date,
    compared with −log(ratio);
  - share basis of extended-hours bars: after-hours of the previous day and pre-market of the ex-date, as the median
    log price relative to the previous regular close (old basis ≈ 0, new basis ≈ −log(ratio));
  - largest 1-minute |log return| inside the regular sessions of both days (a mixed basis would show a jump ≈ log(ratio));
  - daily volume on the ex-date relative to the prior 5 sessions (raw shares should rise ≈ ratio×).
After `adjust_splits`: the same overnight gap and volume ratio (should be ordinary).
Then a scan of every symbol and session for split-like moves not in the table: regular-session overnight |log gap| > 0.25
after adjustment, and 1-minute |log return| > 0.25 inside regular hours.

  .venv/bin/python scripts/corporate_actions/validate_splits_in_feed.py
"""
from __future__ import annotations

import datetime as dt
import json
import math

import polars as pl

from aistocks import config, io
from aistocks.corporate_actions import SPLITS, adjust_splits


def with_clock(df: pl.DataFrame) -> pl.DataFrame:
    loc = pl.col("ts_utc").dt.convert_time_zone(config.TZ)
    return df.with_columns(loc.dt.date().alias("date"),
                           (loc.dt.hour().cast(pl.Int32) * 60 + loc.dt.minute().cast(pl.Int32)).alias("mod"))


def daily(df: pl.DataFrame) -> pl.DataFrame:
    reg = df.filter((pl.col("mod") >= 570) & (pl.col("mod") < 960))  # 09:30-16:00; early closes simply have fewer bars
    return (reg.sort("ts_utc").group_by("symbol", "date")
            .agg(pl.col("open").first().alias("first_open"), pl.col("close").last().alias("last_close"),
                 pl.col("volume").sum().alias("volume"),
                 (pl.col("close").log().diff().abs().max()).alias("max_1m_abs"))
            .sort("symbol", "date"))


def main():
    raw = with_clock(io.load_dev())
    adj = with_clock(adjust_splits(io.load_dev()))
    d_raw, d_adj = daily(raw), daily(adj)
    out = {"splits": [], "unexplained": {}}
    print(f"{'sym':5} {'ex_date':10} {'ratio':>5} {'−log r':>7} {'raw gap':>8} {'adj gap':>8} {'AH prev':>8} {'PM ex':>8} "
          f"{'max1m prev/ex':>14} {'vol× raw':>8} {'vol× adj':>8}")
    for s in SPLITS:
        def day_rows(d, sym):
            return d.filter(pl.col("symbol") == sym).with_row_index("i")
        r, a = day_rows(d_raw, s.symbol), day_rows(d_adj, s.symbol)
        i = r.filter(pl.col("date") == s.ex_date)["i"].item()
        prev, ex = r.row(i - 1, named=True), r.row(i, named=True)
        aprev, aex = a.row(i - 1, named=True), a.row(i, named=True)
        vol_prior_raw = r.slice(i - 5, 5)["volume"].mean()
        vol_prior_adj = a.slice(i - 5, 5)["volume"].mean()
        ext = raw.filter(pl.col("symbol") == s.symbol)
        ah = ext.filter((pl.col("date") == prev["date"]) & (pl.col("mod") >= 960))["close"]
        pm = ext.filter((pl.col("date") == s.ex_date) & (pl.col("mod") < 570))["close"]
        rel = lambda x: math.log(x.median() / prev["last_close"]) if len(x) else float("nan")
        row = {"symbol": s.symbol, "ex_date": str(s.ex_date), "ratio": s.ratio, "expected_gap": -math.log(s.ratio),
               "raw_gap": math.log(ex["first_open"] / prev["last_close"]),
               "adj_gap": math.log(aex["first_open"] / aprev["last_close"]),
               "after_hours_prev_rel": rel(ah), "n_after_hours_prev": len(ah),
               "pre_market_ex_rel": rel(pm), "n_pre_market_ex": len(pm),
               "max_1m_abs_prev": prev["max_1m_abs"], "max_1m_abs_ex": ex["max_1m_abs"],
               "vol_ratio_raw": ex["volume"] / vol_prior_raw, "vol_ratio_adj": aex["volume"] / vol_prior_adj}
        out["splits"].append(row)
        print(f"{s.symbol:5} {s.ex_date} {s.ratio:5g} {row['expected_gap']:+7.3f} {row['raw_gap']:+8.3f} {row['adj_gap']:+8.4f} "
              f"{row['after_hours_prev_rel']:+8.3f} {row['pre_market_ex_rel']:+8.3f} "
              f"{row['max_1m_abs_prev']:6.3f}/{row['max_1m_abs_ex']:6.3f} {row['vol_ratio_raw']:8.2f} {row['vol_ratio_adj']:8.2f}")

    gaps = d_adj.with_columns((pl.col("first_open") / pl.col("last_close").shift(1).over("symbol")).log().alias("g"))
    big_gaps = gaps.filter(pl.col("g").abs() > 0.25).select("symbol", "date", "g")
    big_1m = d_raw.filter(pl.col("max_1m_abs") > 0.25).select("symbol", "date", "max_1m_abs")
    out["unexplained"] = {"adjusted_overnight_gaps_gt_0.25": big_gaps.to_dicts(),
                          "raw_regular_1m_moves_gt_0.25": big_1m.to_dicts()}
    print(f"\nadjusted overnight |gap| > 0.25 anywhere: {big_gaps.height}  {big_gaps.to_dicts()}")
    print(f"raw regular-session 1-min |move| > 0.25 anywhere: {big_1m.height}  {big_1m.to_dicts()}")
    path = config.ROOT / "docs/experiments/split_feed_validation.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("wrote", path)


if __name__ == "__main__":
    main()
