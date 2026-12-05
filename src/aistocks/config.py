"""Project-wide constants. Times are minutes after midnight America/New_York."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TZ = "America/New_York"
RTH_OPEN_MIN = 9 * 60 + 30  # 09:30
RTH_CLOSE_MIN = 16 * 60  # 16:00 (exclusive: last regular bar starts 15:59)
FULL_SESSION_BARS = RTH_CLOSE_MIN - RTH_OPEN_MIN  # 390

DEV_PARQUET = ROOT / "data/processed/dev_all_hours.parquet"
HOLDOUT_DIR = ROOT / "data/holdout_locked"
HOLDOUT_FIRST_SESSION = dt.date(2026, 7, 10)  # final 90 sessions; see data/HOLDOUT_BOUNDARY.txt
RAW_SHA256 = "9ca9434070aa05c9cc696e9d952ddae930af7fdb0b72a548827b57cab7890970"

SYMBOLS = (
    "SPY", "QQQ", "IWM", "DIA", "EEM", "XLF", "XLK", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB",
    "XLRE", "AAPL", "MSFT", "AMZN", "GOOG", "META", "NVDA", "TSLA", "JPM", "BAC", "WMT", "COST", "UNH",
    "JNJ", "XOM", "CVX",
)
