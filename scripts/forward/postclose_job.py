"""F01 post-close job: score every unscored forecast bundle whose session's bars are available.

Live (scheduled weekdays ~18:30 ET by launchd):
  PYTHONPATH=src .venv/bin/python scripts/forward/postclose_job.py
Dry run on development data:
  PYTHONPATH=src .venv/bin/python scripts/forward/postclose_job.py --replay

For each bundle: (1) manifest hashes match the files (no edits after stamping); (2) the timestamp token verifies
against manifest.json and its genTime precedes 09:30 ET on the target session; (3) the forecasts are recomputed
independently from the stored inputs and frozen coefficients and must match; (4) realised RV² of the target session;
(5) QLIKE for har and harx appended to forward/scores.csv with the validity flags. A bundle failing (1)-(3) is
recorded as invalid and excluded from the test. Bundles are scored once.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "forward"))
from aistocks import forward as fw, timestamping as ts  # noqa: E402
import data_source  # noqa: E402

RUNS = ROOT / "forward" / "runs"


def tsa_chain(url: str | None, local_dir: Path) -> tuple[str, str | None]:
    if url == "local-test-tsa":
        return str(local_dir / "ca.crt"), None
    for t in ts.DEFAULT_TSAS:
        if t["url"] == url:
            return t["cafile"], t.get("untrusted")
    return ts.DEFAULT_CAFILE, None


def score_bundle(bundle: Path, src, replay: bool) -> list[dict] | None:
    doc = json.loads((bundle / "forecast.json").read_text())
    target = dt.date.fromisoformat(doc["target_session"])
    manifest_ok, bad = fw.check_manifest(bundle)
    t = json.loads((bundle / "timestamp.json").read_text())
    local_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "f01_local_tsa"
    if t.get("status") in ("granted", "Granted") and (bundle / "timestamp.tsr").exists():
        cafile, untrusted = tsa_chain(t.get("tsa_url"), local_dir)
        token_ok, msg = ts.verify(bundle / "timestamp.tsr", bundle / "manifest.json", cafile, untrusted)
        gen = ts.reply_info(bundle / "timestamp.tsr")["gen_time_utc"]
    else:
        token_ok, msg, gen = False, f"no token ({t.get('status')})", None
    if replay:
        g = fw.gen_time_et(gen)
        before_open = g is not None and (g - dt.timedelta(seconds=t.get("replay_clock_offset_s", 0))) < \
            dt.datetime.combine(target, fw.OPEN, tzinfo=fw.ET)
    else:
        before_open = fw.stamped_before_open(gen, target)
    syms = doc["symbols"]
    H3, E = np.array(doc["inputs"]["har3"]), np.array(doc["inputs"]["events"])
    coef_ok = doc["code"]["coef_sha256"] == ts.sha256_file(fw.COEF_FILE)
    F_re = fw.forecasts(H3, E, fw.load_coefficients(), syms)
    recompute_ok = coef_ok and all(np.allclose(np.array(doc["forecast_variance"][k], float), F_re[k], rtol=1e-10,
                                               equal_nan=True) for k in ("har", "harx"))
    try:
        tv = src.rv2_on(target)
    except (ValueError, KeyError):
        return None  # bars not available yet
    L = fw.score(tv, {k: np.array(doc["forecast_variance"][k], float) for k in ("har", "harx")})
    valid = manifest_ok and token_ok and before_open and recompute_ok
    return [{"target_session": target.isoformat(), "symbol": s, "rv2": float(tv[j]),
             "F_har": doc["forecast_variance"]["har"][j], "F_harx": doc["forecast_variance"]["harx"][j],
             "qlike_har": float(L["har"][j]), "qlike_harx": float(L["harx"][j]),
             "earnings": float(E[j, 0]), "valid": valid, "manifest_ok": manifest_ok, "token_ok": token_ok,
             "before_open": before_open, "recompute_ok": recompute_ok, "gen_time_utc": gen,
             "mode": doc["mode"], "note": "" if valid else (",".join(bad) or msg)} for j, s in enumerate(syms)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true", help="dry run: score replay bundles from development data")
    ap.add_argument("--runs", default=str(RUNS))
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    scores_path = runs.parent / ("scores_replay.csv" if a.replay else "scores.csv")
    done = set(pl.read_csv(scores_path)["target_session"].to_list()) if scores_path.exists() else set()
    src = data_source.replay() if a.replay else data_source.live()
    new = []
    for b in sorted(p for p in runs.iterdir() if (p / "manifest.json").exists()) if runs.exists() else []:
        if b.name in done:
            continue
        rows = score_bundle(b, src, a.replay)
        if rows is None:
            print(f"{b.name}: bars not available yet")
            continue
        new += rows
        r0 = rows[0]
        ok = [x for x in rows if np.isfinite(x["qlike_har"]) and np.isfinite(x["qlike_harx"])]
        print(f"{b.name}: valid {r0['valid']} (manifest {r0['manifest_ok']}, token {r0['token_ok']}, before 09:30 "
              f"{r0['before_open']}, recompute {r0['recompute_ok']}); mean QLIKE har "
              f"{np.mean([x['qlike_har'] for x in ok]):.4f} vs harx {np.mean([x['qlike_harx'] for x in ok]):.4f}"
              f"{'' if r0['valid'] else '  NOTE: ' + r0['note']}")
    if new:
        df = pl.DataFrame(new)
        if scores_path.exists():
            df = pl.concat([pl.read_csv(scores_path, schema_overrides={"note": pl.Utf8, "gen_time_utc": pl.Utf8}), df],
                           how="diagonal_relaxed")
        df.write_csv(scores_path)
        print(f"appended {len(new)} rows -> {scores_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
