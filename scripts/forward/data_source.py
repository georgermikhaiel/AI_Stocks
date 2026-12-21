"""Bar sources for the F01 daily jobs.

replay(): development data only (dry runs). Refuses any session on or after the holdout start.
live():   not connected yet: the Databento purchase is deferred by the owner. When connected it must (1) check
          Databento's get_dataset_condition reports the session 'available' and record last_modified_date, (2) fetch
          that session's EQUS.MINI ohlcv-1m bars for the 30 symbols, (3) append them to forward/bars/ (git-ignored).
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aistocks import config  # noqa: E402

CACHE = ROOT / "data/processed/F01_dev_rv2.npz"  # git-ignored
REPLAY_CAL = ROOT / "forward/replay/calendar_replay.csv"


class _Replay:
    def __init__(self):
        if not CACHE.exists():
            import run_e03
            v, _ = run_e03.load_dev_vol()
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez(CACHE, dates=np.array([d.isoformat() for d in v.dates]), symbols=np.array(v.symbols), rv2=v.rv2)
        z = np.load(CACHE)
        self.dates = [dt.date.fromisoformat(d) for d in z["dates"]]
        self.symbols = [str(s) for s in z["symbols"]]
        self.rv2 = z["rv2"]
        if max(self.dates) >= config.HOLDOUT_FIRST_SESSION:
            raise RuntimeError("holdout session in replay data")

    def rv2_through(self, as_of: dt.date):
        if as_of >= config.HOLDOUT_FIRST_SESSION:
            raise RuntimeError("replay may not reach the holdout")
        k = sum(d <= as_of for d in self.dates)
        return self.dates[:k], self.symbols, self.rv2[:k].copy()

    def rv2_on(self, session: dt.date) -> np.ndarray:
        if session >= config.HOLDOUT_FIRST_SESSION:
            raise RuntimeError("replay may not reach the holdout")
        return self.rv2[self.dates.index(session)].copy()


def replay() -> _Replay:
    return _Replay()


def live():
    raise SystemExit("live bar source not connected: the Databento purchase is deferred (see F01 §5). "
                     "Use --replay-target for a dry run.")


def replay_calendar() -> Path:
    """Announced-calendar stand-in for dry runs, built from the hindsight 8-K table: each release is entered as if
    retrieved 14 days earlier, timing BMO/AMC from the filing time. Labelled 'replay' in source_url."""
    if REPLAY_CAL.exists():
        return REPLAY_CAL
    e = pl.read_csv(ROOT / "data/events/earnings.csv")
    rows = []
    for r in e.iter_rows(named=True):
        acc = dt.datetime.fromisoformat(r["accepted_et"])
        timing = "BMO" if acc.time() < dt.time(9, 30) else "AMC"
        rows.append({"symbol": r["symbol"], "release_date": acc.date().isoformat(), "timing": timing,
                     "status": "confirmed", "source_url": "replay:hindsight-8K",
                     "announced_at_et": (acc - dt.timedelta(days=14)).strftime("%Y-%m-%dT%H:%M"),
                     "retrieved_at_et": (acc - dt.timedelta(days=14)).strftime("%Y-%m-%dT%H:%M")})
    REPLAY_CAL.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(REPLAY_CAL)
    return REPLAY_CAL
