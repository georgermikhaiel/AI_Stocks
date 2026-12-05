"""Descriptive diagnostic (development data only): size of h-minute returns vs. trading cost.

For each horizon h, take NON-overlapping h-minute close-to-close log returns inside the
regular session (no overnight), per symbol. Report median-across-symbols std (bp), lag-1
autocorrelation, and the directional accuracy a sign forecaster would need just to break
even under round-trip costs c: p* = 0.5 + c / (2 E|r|).
Split days are excluded per symbol (returns never cross sessions, so splits only matter overnight).
"""
import polars as pl

df = pl.read_parquet("data/processed/dev_all_hours.parquet")
df = df.with_columns(pl.col("ts_utc").dt.convert_time_zone("America/New_York").alias("et"))
df = df.with_columns(
    pl.col("et").dt.date().alias("d"),
    (pl.col("et").dt.hour().cast(pl.Int32) * 60 + pl.col("et").dt.minute().cast(pl.Int32)).alias("m"),
).filter((pl.col("m") >= 570) & (pl.col("m") < 960))
# forward-fill onto a full minute grid per symbol-session so that "h minutes" means clock time
grid = df.select("d").unique().join(pl.DataFrame({"m": list(range(570, 960))}), how="cross")
rows = []
for sym in sorted(df["symbol"].unique()):
    s = grid.join(df.filter(pl.col("symbol") == sym).select("d", "m", "close"), on=["d", "m"], how="left")
    s = s.sort("d", "m").with_columns(pl.col("close").forward_fill().over("d"))
    for h in [1, 5, 15, 30, 60, 120, 390]:
        if h == 390:
            r = s.group_by("d").agg((pl.col("close").drop_nulls().last() / pl.col("close").drop_nulls().first()).log().alias("r"))
        else:
            r = s.filter((pl.col("m") - 570) % h == 0).sort("d", "m").with_columns(
                (pl.col("close").shift(-1).over("d") / pl.col("close")).log().alias("r")
            ).drop_nulls("r")
        r = r.sort("d").with_columns(pl.col("r").shift(1).alias("rl"))
        rows.append({"symbol": sym, "h": h, "std_bp": r["r"].std() * 1e4, "mean_abs_bp": r["r"].abs().mean() * 1e4,
                     "ac1": r.drop_nulls().select(pl.corr("r", "rl")).item(), "n": r.height})
t = pl.DataFrame(rows)
summ = t.group_by("h").agg(
    pl.col("std_bp").median().round(2), pl.col("mean_abs_bp").median().round(2).alias("med_E|r|_bp"),
    pl.col("ac1").median().round(4).alias("median_ac1"), pl.col("n").median().alias("n_per_symbol"),
).sort("h").with_columns(
    (0.5 + 2 / (2 * pl.col("med_E|r|_bp"))).round(3).alias("p_breakeven_2bp"),
    (0.5 + 5 / (2 * pl.col("med_E|r|_bp"))).round(3).alias("p_breakeven_5bp"),
)
pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(200)
print(summ)
summ.write_csv("docs/experiments/E00_horizon_cost_diagnostic.csv")
t.write_csv("docs/experiments/E00_horizon_cost_diagnostic_by_symbol.csv")
