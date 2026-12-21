"""F01 pre-open job: forecast next-session variance with the frozen HAR and HAR-X models, write a forecast bundle and
get it trusted-timestamped before 09:30 ET. Writes only under forward/ (git-ignored: never pushed with the code repo).

Live (launchd runs it several times each weekday morning; the first run inside 07:00-09:15 ET with the as-of bars
available writes the bundle, later runs exit; non-session days exit quietly):
  PYTHONPATH=src .venv/bin/python scripts/forward/preopen_job.py
Dry run on development data (no network: local test TSA):
  PYTHONPATH=src .venv/bin/python scripts/forward/preopen_job.py --replay-target 2026-07-09 --tsa local

Steps: (1) target = today's session, as-of = previous session; refuse outside 07:00-09:15 ET. (2) Bars through the as-of
session (live: local store filled by the data fetch, gated on Databento reporting the as-of date 'available'). (3) HAR
terms, event flags (earnings only from calendar rows retrieved before now). (4) Frozen forecasts. (5) Bundle =
forecast.json + calendar snapshot + manifest.json. (6) RFC 3161 token on manifest.json; genTime must precede 09:30 ET.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "forward"))
from aistocks import config, forward as fw, timestamping as ts  # noqa: E402
from aistocks.dataset import load_events  # noqa: E402
import data_source  # noqa: E402

OUT = ROOT / "forward" / "runs"
LIVE_CALENDAR = ROOT / "forward" / "calendar" / "earnings_announced.csv"


def code_version() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "src", "scripts")),
            "coef_sha256": ts.sha256_file(fw.COEF_FILE)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-target", help="dry run: development session to forecast (as if it were today)")
    ap.add_argument("--now", help="override clock (ISO, ET); replay default: target 08:40 ET")
    ap.add_argument("--tsa", choices=("live", "local", "none"), default="live")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--calendar", help="announced-earnings calendar CSV (replay default: built from the 8-K table)")
    a = ap.parse_args(argv)

    replay = a.replay_target is not None
    if replay:
        target = dt.date.fromisoformat(a.replay_target)
        now = dt.datetime.fromisoformat(a.now).replace(tzinfo=fw.ET) if a.now else \
            dt.datetime.combine(target, dt.time(8, 40), tzinfo=fw.ET)
    else:
        now = dt.datetime.now(fw.ET) if not a.now else dt.datetime.fromisoformat(a.now).replace(tzinfo=fw.ET)
        target = now.date()
    if not fw.is_session(target):
        print(f"{target} is not a session; nothing to do")
        return 0
    if not (fw.WINDOW_START <= now.time() <= fw.DECISION_DEADLINE) or now.date() != target:
        print(f"refused: {now:%Y-%m-%d %H:%M} ET is outside the 07:00-09:15 ET window of {target}")
        return 2
    as_of = fw.prev_session(target)

    src = data_source.replay() if replay else data_source.live()
    dates, symbols, rv2 = src.rv2_through(as_of)  # rows up to and including as_of only
    if dates[-1] != as_of:
        print(f"refused: bars through {as_of} not available (latest {dates[-1]})")
        return 3
    cal_path = Path(a.calendar) if a.calendar else (data_source.replay_calendar() if replay else LIVE_CALENDAR)
    cal = fw.load_calendar(cal_path)
    earn, used = fw.earnings_flags(target, symbols, cal, now)
    E = fw.event_matrix(target, symbols, earn, load_events())
    H3 = fw.har3_asof(rv2)
    coef = fw.load_coefficients()
    F = fw.forecasts(H3, E, coef, symbols)

    bundle = Path(a.out) / target.isoformat()
    if (bundle / "manifest.json").exists():
        print(f"{target}: bundle already exists (bundles are never overwritten); nothing to do")
        return 0
    bundle.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cal_path, bundle / "calendar_snapshot.csv") if Path(cal_path).exists() else \
        (bundle / "calendar_snapshot.csv").write_text(",".join(fw.CALENDAR_COLUMNS) + "\n")
    doc = {"target_session": target.isoformat(), "as_of_session": as_of.isoformat(), "created_at_et": now.isoformat(),
           "mode": "REPLAY (development data, dry run)" if replay else "LIVE", "code": code_version(),
           "symbols": list(symbols), "events_order": list(fw.EVENTS),
           "inputs": {"har3": H3.tolist(), "events": E.tolist()},
           "forecast_variance": {k: v.tolist() for k, v in F.items()},
           "earnings_entries_used": used}
    (bundle / "forecast.json").write_text(json.dumps(doc, indent=1))
    manifest = fw.write_manifest(bundle, ["forecast.json", "calendar_snapshot.csv"])

    if a.tsa == "none":
        t = {"status": "skipped"}
    elif a.tsa == "local":
        d = Path(os.environ.get("TMPDIR", "/tmp")) / "f01_local_tsa"
        ts.make_local_tsa(d)
        t = ts.stamp(manifest, bundle, ts.local_tsas(d), sender=ts.local_tsa_sender(d))
    else:
        t = ts.stamp(manifest, bundle)
    if replay:  # the TSA clock is real time: judge the deadline on the replay clock (genTime minus the offset)
        offset = dt.datetime.now(fw.ET) - now
        t["replay_clock_offset_s"] = offset.total_seconds()
        g = fw.gen_time_et(t.get("gen_time_utc"))
        t["before_open"] = g is not None and (g - offset) < dt.datetime.combine(target, fw.OPEN, tzinfo=fw.ET)
    else:
        t["before_open"] = fw.stamped_before_open(t.get("gen_time_utc"), target)
    t["gen_time_et"] = (g.isoformat() if (g := fw.gen_time_et(t.get("gen_time_utc"))) else None)
    (bundle / "timestamp.json").write_text(json.dumps(t, indent=1))
    n_e = int(earn.sum())
    print(f"{target}: forecasts for {len(symbols)} assets (as of {as_of}; earnings flags {n_e}; "
          f"macro {int(E[0, 1])}, fomc {int(E[0, 2])}, early close {int(E[0, 3])}); bundle {bundle}")
    print(f"timestamp: {t['status']} via {t.get('tsa_url')}, genTime {t.get('gen_time_et')}, verified "
          f"{t.get('verified')}, before 09:30 ET: {t['before_open']}")
    for e in t.get("errors", []):
        print("  TSA error:", e)
    return 0 if t["before_open"] or a.tsa == "none" else 5


if __name__ == "__main__":
    sys.exit(main())
