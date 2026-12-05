"""Integration checks on the real development data (skipped when the parquet is absent).

These never touch the holdout: io.load_dev asserts the data ends before the holdout boundary.
"""
import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from aistocks import calendar, config, io
from aistocks.corporate_actions import SPLITS, adjust_splits, unexplained_gaps
from aistocks.features import compute_features, first_open, last_close
from aistocks.labels import forward_log_return
from aistocks.panel import build_panel, ffill_close

pytestmark = [pytest.mark.data, pytest.mark.skipif(not config.DEV_PARQUET.exists(), reason="no local data")]


@pytest.fixture(scope="module")
def raw():
    return io.load_dev()


@pytest.fixture(scope="module")
def sessions():
    return calendar.sessions(dt.date(2023, 4, 3), config.HOLDOUT_FIRST_SESSION - dt.timedelta(days=1))


def _daily(p):
    cff, _ = ffill_close(p)
    fo, _ = first_open(p)
    lc = last_close(p, cff)
    S, A = fo.shape
    return pl.DataFrame({
        "symbol": np.repeat(np.array(p.symbols)[None, :], S, 0).ravel(),
        "date": pl.Series(np.repeat(np.array(p.dates, dtype="datetime64[D]")[:, None], A, 1).ravel()).cast(pl.Date),
        "first_open": fo.ravel(), "last_close": lc.ravel(),
    })


@pytest.fixture(scope="module")
def panel_unadjusted(raw, sessions):
    return build_panel(raw, sessions, list(config.SYMBOLS))


@pytest.fixture(scope="module")
def panel(raw, sessions):
    return build_panel(adjust_splits(raw), sessions, list(config.SYMBOLS))


def test_every_calendar_session_has_data(panel):
    spy = panel.symbols.index("SPY")
    assert len(panel.dates) == 819
    assert (panel.observed[:, :, spy].sum(axis=1) >= 0.95 * panel.n_bars).all()


def test_split_guard_flags_exactly_the_known_splits(panel_unadjusted, panel):
    raw_flags = unexplained_gaps(_daily(panel_unadjusted))
    found = {(r["symbol"], r["date"]) for r in raw_flags.to_dicts()}
    assert found == {(s.symbol, s.ex_date) for s in SPLITS}
    assert unexplained_gaps(_daily(panel)).height == 0


def test_coverage_matches_independent_report(panel):
    rep = json.loads((config.ROOT / "data/dataset_report.json").read_text())
    for row in rep["dev_rth_coverage_per_symbol"]:
        a = panel.symbols.index(row["symbol"])
        cov = panel.observed[:, :, a].sum() / panel.n_bars.sum()
        # report counted a handful of post-early-close bars as regular; allow 0.5 pp
        assert cov == pytest.approx(row["coverage_vs_spy"], abs=0.005), row["symbol"]


def test_features_and_labels_well_formed(panel):
    f = compute_features(panel)
    for name, v in f.items():
        assert not np.isinf(v).any(), name
        inside = v[panel.in_session]
        assert np.isfinite(inside).mean() > 0.5, name
    for h in (15, 60, "close"):
        lab, es, _ = forward_log_return(panel, h)
        valid = np.isfinite(lab)
        k = np.broadcast_to(np.arange(panel.shape[1])[None, :, None], lab.shape)
        assert (es[valid] > k[valid]).all()
        assert np.nanmax(np.abs(lab)) < 0.5, h  # sanity: no absurd intraday label
