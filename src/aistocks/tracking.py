"""Run records: every evaluated configuration is logged (failures included) for trial counting."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import platform
import subprocess
from pathlib import Path

from . import config

RUNS_DIR = config.ROOT / "runs"
TRIALS = config.ROOT / "docs/experiments/TRIALS.csv"
TRIAL_FIELDS = ["trial_id", "date", "experiment", "config_hash", "git_commit", "data_version", "horizon",
                "model", "metric_primary", "value", "ci_low", "ci_high", "notes"]


def git_state() -> tuple[str, bool]:
    def run(*a):
        return subprocess.run(["git", *a], cwd=config.ROOT, capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "HEAD") or "uncommitted", bool(run("status", "--porcelain", "--", "src", "scripts"))


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def record_run(experiment: str, cfg: dict, metrics: dict, trial_row: dict | None = None, runs_dir: Path = RUNS_DIR,
               trials_path: Path = TRIALS) -> Path:
    commit, dirty = git_state()
    rec = {
        "experiment": experiment, "time_utc": dt.datetime.now(dt.UTC).isoformat(), "git_commit": commit,
        "git_dirty": dirty, "config": cfg, "config_hash": config_hash(cfg), "data_sha256": config.RAW_SHA256,
        "python": platform.python_version(), "metrics": metrics,
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{rec['time_utc'][:19].replace(':', '')}_{experiment}_{rec['config_hash']}.json"
    path.write_text(json.dumps(rec, indent=2, default=str))
    if trial_row is not None:
        row = {"date": rec["time_utc"][:10], "experiment": experiment, "config_hash": rec["config_hash"],
               "git_commit": commit + ("+dirty" if dirty else ""), "data_version": "sha256:" + config.RAW_SHA256[:8],
               **trial_row}
        with trials_path.open("a", newline="") as f:
            csv.DictWriter(f, TRIAL_FIELDS).writerow({k: row.get(k, "") for k in TRIAL_FIELDS})
    return path
