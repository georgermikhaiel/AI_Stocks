"""F01 daily-job library: causality of HAR inputs and the announced calendar, frozen forecasts, bundles, timestamps."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aistocks import config, forward as fw, timestamping as ts
from aistocks.e03 import har_cube
from aistocks.e04 import EVENTS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "forward"))


def _cal(rows):
    return pl.DataFrame([dict(zip(fw.CALENDAR_COLUMNS, r)) for r in rows],
                        schema={c: pl.Utf8 for c in fw.CALENDAR_COLUMNS})


def test_har3_asof_uses_only_history():
    rng = np.random.default_rng(0)
    rv2 = rng.lognormal(size=(60, 3))
    k = 40
    a = fw.har3_asof(rv2[: k + 1])
    np.testing.assert_allclose(a, har_cube(rv2)[k])
    rv2_future = rv2.copy()
    rv2_future[k + 1:] *= 100  # the future must not matter
    np.testing.assert_allclose(fw.har3_asof(rv2_future[: k + 1]), a)


def test_effect_session_rules():
    assert fw.effect_session(dt.date(2026, 4, 29), "BMO") == dt.date(2026, 4, 29)
    assert fw.effect_session(dt.date(2026, 4, 29), "AMC") == dt.date(2026, 4, 30)
    assert fw.effect_session(dt.date(2026, 5, 1), "AMC") == dt.date(2026, 5, 4)  # Friday -> Monday
    assert fw.effect_session(dt.date(2026, 4, 29), "unknown") is None


def test_replay_calendar_reproduces_historical_sessions():
    import data_source
    cal = fw.load_calendar(data_source.replay_calendar())
    hist = pl.read_csv(ROOT / "data/events/earnings.csv")
    got = {(r["symbol"], fw.effect_session(dt.date.fromisoformat(r["release_date"]), r["timing"]).isoformat())
           for r in cal.iter_rows(named=True)}
    want = {(r["symbol"], r["session"]) for r in hist.iter_rows(named=True)}
    assert got == want


def test_calendar_causality_and_withdrawal():
    cutoff = dt.datetime(2026, 4, 30, 8, 40, tzinfo=fw.ET)
    syms = ["AAPL", "MSFT", "META", "AMZN"]
    cal = _cal([
        ("AAPL", "2026-04-29", "AMC", "confirmed", "u", "2026-04-01T08:00", "2026-04-02T08:00"),  # counts
        ("MSFT", "2026-04-29", "AMC", "confirmed", "u", "2026-04-30T08:00", "2026-04-30T08:45"),  # retrieved after cutoff
        ("META", "2026-04-29", "AMC", "confirmed", "u", "2026-04-01T08:00", "2026-04-02T08:00"),
        ("META", "2026-04-29", "AMC", "withdrawn", "u", "2026-04-20T08:00", "2026-04-20T09:00"),  # later: cancelled
        ("AMZN", "2026-04-30", "unknown", "confirmed", "u", "2026-04-01T08:00", "2026-04-02T08:00"),  # no timing
    ])
    f, used = fw.earnings_flags(dt.date(2026, 4, 30), syms, cal, cutoff)
    assert f.tolist() == [1.0, 0.0, 0.0, 0.0] and len(used) == 1


def test_event_matrix_known_dates():
    from aistocks.dataset import load_events
    ev = load_events()
    E = fw.event_matrix(dt.date(2026, 4, 29), ["SPY", "AAPL"], np.zeros(2), ev)
    assert E.shape == (2, len(EVENTS)) and E[0, 2] == 1.0  # FOMC day
    assert fw.is_early_close(dt.date(2025, 11, 28)) and not fw.is_early_close(dt.date(2025, 12, 1))


def test_forecasts_match_frozen_formula():
    coef = fw.load_coefficients()
    syms = list(config.SYMBOLS)
    rng = np.random.default_rng(1)
    H3 = rng.normal(-9, 0.5, size=(len(syms), 3))
    E = np.zeros((len(syms), 4))
    E[0, 0] = 1
    F = fw.forecasts(H3, E, coef, syms)
    c = coef["harx"]
    base = c["intercept"] + H3 @ np.array([c["har0"], c["har1"], c["har2"]])
    np.testing.assert_allclose(F["harx"][1:], np.exp(base[1:]) * c["smear"])
    np.testing.assert_allclose(F["harx"][0] / (np.exp(base[0]) * c["smear"]), np.exp(c["earnings"]))
    assert np.all(F["har"] > 0)


def test_manifest_detects_edits(tmp_path):
    (tmp_path / "a.json").write_text("{}")
    fw.write_manifest(tmp_path, ["a.json"])
    assert fw.check_manifest(tmp_path)[0]
    (tmp_path / "a.json").write_text('{"x": 1}')
    assert fw.check_manifest(tmp_path) == (False, ["a.json"])


def test_stamped_before_open():
    d = dt.date(2026, 4, 30)
    assert fw.stamped_before_open("2026-04-30T13:29:59+00:00", d)  # 09:29:59 EDT
    assert not fw.stamped_before_open("2026-04-30T13:30:00+00:00", d)
    assert not fw.stamped_before_open(None, d)


def test_local_tsa_token_verifies_and_detects_tamper(tmp_path):
    tsa = tmp_path / "tsa"
    ts.make_local_tsa(tsa)
    f = tmp_path / "manifest.json"
    f.write_text('{"files": {}}')
    out = tmp_path / "b"
    out.mkdir()
    r = ts.stamp(f, out, ts.local_tsas(tsa), sender=ts.local_tsa_sender(tsa))
    assert r["status"] == "granted" and r["verified"] and r["gen_time_utc"]
    f.write_text('{"files": {"x": 1}}')
    assert not ts.verify(out / "timestamp.tsr", f, str(tsa / "ca.crt"))[0]


def test_stamp_records_network_failure(tmp_path):
    f = tmp_path / "m.json"
    f.write_text("{}")

    def down(tsq, url):
        raise OSError("unreachable")
    r = ts.stamp(f, tmp_path, ({"url": "https://example.invalid", "cafile": ts.DEFAULT_CAFILE},), sender=down)
    assert r["status"] == "failed" and not r["verified"] and r["errors"]


def test_replay_source_refuses_holdout():
    import data_source
    src = data_source.replay()
    with pytest.raises(RuntimeError):
        src.rv2_through(config.HOLDOUT_FIRST_SESSION)
    assert max(src.dates) < config.HOLDOUT_FIRST_SESSION
