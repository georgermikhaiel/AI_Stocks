"""Trading-session calendar from the NYSE (XNYS) calendar in `exchange_calendars`.

An independent source (not inferred from our own bars), cross-checked against the data in tests.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import exchange_calendars as xc
import numpy as np

from . import config


@dataclass(frozen=True)
class Session:
    date: dt.date
    n_bars: int  # number of regular 1-minute bars (390 normally, 210 on 13:00 early closes)

    @property
    def close_min(self) -> int:
        return config.RTH_OPEN_MIN + self.n_bars


def sessions(start: dt.date, end: dt.date) -> list[Session]:
    cal = xc.get_calendar("XNYS")
    idx = cal.sessions_in_range(str(start), str(end))
    out = []
    for s in idx:
        open_ = cal.session_open(s).tz_convert(config.TZ)
        close = cal.session_close(s).tz_convert(config.TZ)
        if (open_.hour, open_.minute) != (9, 30):
            raise ValueError(f"unexpected open {open_} on {s.date()}")
        n = int((close - open_).total_seconds() // 60)
        out.append(Session(s.date(), n))
    return out


def session_lengths(sess: list[Session]) -> np.ndarray:
    return np.array([s.n_bars for s in sess], dtype=np.int64)
