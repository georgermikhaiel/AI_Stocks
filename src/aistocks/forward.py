"""F01 forward test: frozen HAR / HAR-X forecasts for one target session, the announced earnings calendar, forecast
bundles and their scoring. See docs/experiments/F01_forward_test_plan_DRAFT.md.

Causality rules enforced here:
- HAR inputs use realised variance of sessions up to and including the as-of session only.
- An earnings entry counts only if it was retrieved before the bundle's creation time.
- Coefficients come from the frozen file (F01_harx_coefficients.json); nothing is refit.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from . import calendar, config
from .e03 import qlike
from .e04 import EVENTS
from .volatility import har_terms

ET = ZoneInfo("America/New_York")
WINDOW_START = dt.time(7, 0)
DECISION_DEADLINE = dt.time(9, 15)
OPEN = dt.time(9, 30)
COEF_FILE = config.ROOT / "docs/experiments/F01_harx_coefficients.json"
CALENDAR_COLUMNS = ("symbol", "release_date", "timing", "status", "source_url", "announced_at_et", "retrieved_at_et")


# ----------------------------------------------------------------- inputs

def load_coefficients(path: Path = COEF_FILE) -> dict:
    return json.loads(Path(path).read_text())["H1"]


def har3_asof(rv2_hist: np.ndarray) -> np.ndarray:
    """(A, 3) log HAR terms at the last row of `rv2_hist` (sessions up to the as-of session)."""
    h = har_terms(rv2_hist)
    return np.stack([h["har_1"][-1], h["har_5"][-1], h["har_22"][-1]], axis=-1)


def next_session(d: dt.date) -> dt.date:
    return calendar.sessions(d + dt.timedelta(days=1), d + dt.timedelta(days=10))[0].date


def prev_session(d: dt.date) -> dt.date:
    return calendar.sessions(d - dt.timedelta(days=10), d - dt.timedelta(days=1))[-1].date


def is_session(d: dt.date) -> bool:
    s = calendar.sessions(d, d)
    return bool(s) and s[0].date == d


def is_early_close(d: dt.date) -> bool:
    s = calendar.sessions(d, d)
    return bool(s) and s[0].n_bars < config.FULL_SESSION_BARS


def load_calendar(path: Path) -> pl.DataFrame:
    """The announced-earnings calendar: one row per (symbol, release date) observation, appended, never edited."""
    if not Path(path).exists():
        return pl.DataFrame({c: [] for c in CALENDAR_COLUMNS}, schema={c: pl.Utf8 for c in CALENDAR_COLUMNS})
    df = pl.read_csv(path, schema_overrides={c: pl.Utf8 for c in CALENDAR_COLUMNS})
    missing = set(CALENDAR_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"calendar missing columns {sorted(missing)}")
    return df


def effect_session(release_date: dt.date, timing: str) -> dt.date | None:
    """First regular session whose trading reflects the release: BMO -> that day (if a session, else next);
    AMC -> next session. Any other timing -> None (entry not used until a later observation gives BMO/AMC)."""
    if timing == "BMO":
        return release_date if is_session(release_date) else next_session(release_date)
    if timing == "AMC":
        return next_session(release_date)
    return None


def earnings_flags(target: dt.date, symbols, cal: pl.DataFrame, cutoff_et: dt.datetime) -> tuple[np.ndarray, list]:
    """(A,) own-earnings flags for `target` from calendar rows retrieved strictly before `cutoff_et`. For each
    (symbol, release_date) the latest such observation decides (status 'confirmed' counts, 'withdrawn' cancels)."""
    flags = np.zeros(len(symbols))
    used = []
    if cal.height == 0:
        return flags, used
    rows = [r for r in cal.iter_rows(named=True)
            if dt.datetime.fromisoformat(r["retrieved_at_et"]).replace(tzinfo=ET) < cutoff_et]
    latest = {}
    for r in sorted(rows, key=lambda r: r["retrieved_at_et"]):
        latest[(r["symbol"], r["release_date"])] = r
    si = {s: j for j, s in enumerate(symbols)}
    for (sym, rd), r in latest.items():
        if r["status"] != "confirmed" or sym not in si:
            continue
        if effect_session(dt.date.fromisoformat(rd), r["timing"]) == target:
            flags[si[sym]] = 1.0
            used.append(r)
    return flags, used


def macro_flags(target: dt.date, events: pl.DataFrame | None) -> tuple[float, float]:
    if events is None:
        return 0.0, 0.0
    ev = events.filter(pl.col("date") == target)["event"].to_list()
    return float(any(e in ("CPI", "NFP") for e in ev)), float("FOMC" in ev)


def event_matrix(target: dt.date, symbols, earn: np.ndarray, events) -> np.ndarray:
    """(A, 4) in EVENTS order: earnings, macro, fomc, early_close."""
    macro, fomc = macro_flags(target, events)
    A = len(symbols)
    return np.column_stack([earn, np.full(A, macro), np.full(A, fomc), np.full(A, float(is_early_close(target)))])


def forecasts(H3: np.ndarray, E: np.ndarray, coef: dict, symbols) -> dict[str, np.ndarray]:
    """Next-session variance forecasts: per-asset `har` and pooled `harx`, from frozen coefficients only."""
    c = coef["harx"]
    lin = c["intercept"] + sum(c[f"har{i}"] * H3[:, i] for i in range(3)) + sum(c[k] * E[:, j] for j, k in enumerate(EVENTS))
    harx = np.exp(lin) * c["smear"]
    har = np.full(len(symbols), np.nan)
    for j, s in enumerate(symbols):
        p = coef["har_per_asset"][s]
        har[j] = np.exp(p["intercept"] + sum(b * H3[j, i] for i, b in enumerate(p["har"]))) * p["smear"]
    return {"har": har, "harx": harx}


# ----------------------------------------------------------------- bundles

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_manifest(bundle: Path, files: list[str]) -> Path:
    m = {"files": {f: sha256_bytes((bundle / f).read_bytes()) for f in files}}
    p = bundle / "manifest.json"
    p.write_text(json.dumps(m, indent=2, sort_keys=True))
    return p


def check_manifest(bundle: Path) -> tuple[bool, list[str]]:
    m = json.loads((bundle / "manifest.json").read_text())["files"]
    bad = [f for f, h in m.items() if not (bundle / f).exists() or sha256_bytes((bundle / f).read_bytes()) != h]
    return not bad, bad


def gen_time_et(gen_time_utc: str | None) -> dt.datetime | None:
    return None if not gen_time_utc else dt.datetime.fromisoformat(gen_time_utc).astimezone(ET)


def stamped_before_open(gen_time_utc: str | None, target: dt.date) -> bool:
    g = gen_time_et(gen_time_utc)
    return g is not None and g < dt.datetime.combine(target, OPEN, tzinfo=ET)


def score(tv: np.ndarray, F: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: qlike(tv, v) for k, v in F.items()}
