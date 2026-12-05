"""Data loading with a hard guard around the protected holdout.

The holdout can only be read through `load_holdout`, which requires an unlock file whose
contents record the user's explicit approval. No such file exists until the user approves.
"""
from __future__ import annotations

import polars as pl

from . import config


class HoldoutAccessError(RuntimeError):
    pass


def assert_no_holdout(df: pl.DataFrame, ts_col: str = "ts_utc") -> None:
    """Raise if any row falls on or after the first holdout session (in New York time)."""
    if df.height == 0:
        return
    last = df.select(pl.col(ts_col).dt.convert_time_zone(config.TZ).dt.date().max()).item()
    if last >= config.HOLDOUT_FIRST_SESSION:
        raise HoldoutAccessError(f"data reaches {last}, holdout starts {config.HOLDOUT_FIRST_SESSION}")


def load_dev(path=config.DEV_PARQUET) -> pl.DataFrame:
    df = pl.read_parquet(path)
    assert_no_holdout(df)
    return df


def load_holdout(unlock_file=config.ROOT / "data/HOLDOUT_UNLOCK_APPROVAL.txt") -> pl.DataFrame:
    if not unlock_file.exists() or "APPROVED BY USER" not in unlock_file.read_text():
        raise HoldoutAccessError(
            "Holdout is locked. It may only be unlocked with the user's explicit approval, "
            "recorded in data/HOLDOUT_UNLOCK_APPROVAL.txt, for one pre-registered final evaluation."
        )
    return pl.read_parquet(config.HOLDOUT_DIR / "holdout_all_hours.parquet")
