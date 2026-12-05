"""Verify the Databento EQUS.MINI OHLCV-1m file and physically split off the protected holdout.

What this does (and deliberately does NOT do):
  * Checks the file hash against the Databento manifest.
  * Counts rows overall, per symbol, regular-session (09:30-16:00 America/New_York).
  * Builds the list of trading sessions from the data and marks the final 90 as HOLDOUT.
  * Writes development data (pre-holdout) and holdout data to separate parquet files.
  * Reports only *counts and calendar facts* for the holdout period. It never computes
    returns, prices statistics or anything outcome-related on holdout rows.

Usage: .venv/bin/python scripts/verify_and_split.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/equs-mini-20230403-20261115.ohlcv-1m.csv.zst"
MANIFEST = ROOT / "data/raw/manifest.json"
HOLDOUT_SESSIONS = 90
TZ = "America/New_York"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    report: dict = {}
    expected = next(
        f["hash"].split(":")[1]
        for f in json.loads(MANIFEST.read_text())["files"]
        if f["filename"] == RAW.name
    )
    actual = sha256(RAW)
    assert actual == expected, f"hash mismatch {actual} != {expected}"
    report["sha256"] = actual

    df = pl.read_csv(
        RAW,
        schema_overrides={
            "ts_event": pl.Utf8,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Int64,
        },
    )
    df = df.with_columns(
        pl.col("ts_event").str.to_datetime(time_unit="ns", time_zone="UTC").alias("ts_utc")
    ).with_columns(pl.col("ts_utc").dt.convert_time_zone(TZ).alias("ts_et"))
    df = df.with_columns(
        pl.col("ts_et").dt.date().alias("date"),
        (pl.col("ts_et").dt.hour().cast(pl.Int32) * 60 + pl.col("ts_et").dt.minute().cast(pl.Int32)).alias("minute_of_day"),
    )
    report["rows_total"] = df.height
    report["symbols"] = sorted(df["symbol"].unique().to_list())
    report["n_symbols"] = len(report["symbols"])
    report["first_ts_utc"] = str(df["ts_utc"].min())
    report["last_ts_utc"] = str(df["ts_utc"].max())
    report["rtype_values"] = df["rtype"].unique().to_list()
    report["publisher_ids"] = df["publisher_id"].unique().to_list()
    # one instrument_id per symbol? (instrument ids can change over time)
    ids = df.group_by("symbol").agg(pl.col("instrument_id").n_unique().alias("n_ids"))
    report["symbols_with_multiple_instrument_ids"] = ids.filter(pl.col("n_ids") > 1).to_dicts()

    # duplicates
    report["duplicate_symbol_ts"] = int(df.height - df.unique(["symbol", "ts_utc"]).height)
    # basic OHLC sanity (whole file: these are integrity checks, not outcome statistics)
    bad = df.filter(
        (pl.col("high") < pl.max_horizontal("open", "close"))
        | (pl.col("low") > pl.min_horizontal("open", "close"))
        | (pl.col("low") <= 0)
        | (pl.col("volume") < 0)
    )
    report["ohlc_violations"] = bad.height

    rth = df.filter((pl.col("minute_of_day") >= 570) & (pl.col("minute_of_day") < 960))
    report["rows_regular_session"] = rth.height

    # Sessions = dates with regular-session SPY bars
    sessions = (
        rth.filter(pl.col("symbol") == "SPY")
        .group_by("date")
        .agg(
            pl.len().alias("spy_bars"),
            pl.col("minute_of_day").max().alias("last_minute"),
        )
        .sort("date")
    )
    report["n_sessions"] = sessions.height
    report["sessions_spy_bars_lt_390"] = sessions.filter(pl.col("spy_bars") < 390).select(
        pl.col("date").cast(pl.Utf8), "spy_bars", "last_minute"
    ).to_dicts()

    dates = sessions["date"].to_list()
    holdout_start = dates[-HOLDOUT_SESSIONS]
    report["dev_first_session"] = str(dates[0])
    report["dev_last_session"] = str(dates[-HOLDOUT_SESSIONS - 1])
    report["holdout_first_session"] = str(holdout_start)
    report["holdout_last_session"] = str(dates[-1])
    report["n_dev_sessions"] = len(dates) - HOLDOUT_SESSIONS

    # Coverage per symbol in development RTH: fraction of (session, minute) cells with a bar
    dev_rth = rth.filter(pl.col("date") < holdout_start)
    expected_cells = int(sessions.filter(pl.col("date") < holdout_start)["spy_bars"].sum())
    cov = (
        dev_rth.group_by("symbol")
        .agg(pl.len().alias("rth_bars"), pl.col("volume").median().alias("median_1m_volume"))
        .with_columns((pl.col("rth_bars") / expected_cells).round(4).alias("coverage_vs_spy"))
        .sort("coverage_vs_spy")
    )
    report["dev_rth_rows"] = dev_rth.height
    report["dev_rth_coverage_per_symbol"] = cov.to_dicts()

    keep = ["ts_utc", "symbol", "instrument_id", "open", "high", "low", "close", "volume"]
    out = ROOT / "data/processed"
    df.filter(pl.col("date") < holdout_start).select(keep).write_parquet(out / "dev_all_hours.parquet")
    df.filter(pl.col("date") >= holdout_start).select(keep).write_parquet(
        ROOT / "data/holdout_locked/holdout_all_hours.parquet"
    )
    report["holdout_rows_all_hours"] = int(df.filter(pl.col("date") >= holdout_start).height)
    (ROOT / "data/dataset_report.json").write_text(json.dumps(report, indent=2, default=str))
    (ROOT / "data/HOLDOUT_BOUNDARY.txt").write_text(
        f"Protected holdout: final {HOLDOUT_SESSIONS} sessions, {holdout_start} .. {dates[-1]} inclusive.\n"
        "Do not load data/holdout_locked/ for development, selection or tuning.\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "dev_rth_coverage_per_symbol"}, indent=2, default=str))
    print(cov)


if __name__ == "__main__":
    main()
