"""Dividend entitlement, short-side obligation, no double counting, and the dividend table's integrity."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aistocks import calendar, config
from aistocks.accounting import simulate
from aistocks.dividends import (DIVIDENDS_CSV, dividend_matrix, entitled_cash, load_dividends,
                                total_log_return, total_simple_return)
from aistocks.io import HoldoutAccessError

EX = 2  # ex-date session index in the toy examples
DIV = 1.0


def toy_D(n_sessions=5, n_assets=2):
    D = np.zeros((n_sessions, n_assets))
    D[EX, 0] = DIV
    return D


# ------------------------------------------------------------------ entry cases (long)

def test_long_carried_into_ex_date_receives_dividend():
    # bought at the close of the session before the ex-date at 100; stock opens ex-div at 99; sold at that open
    cash = entitled_cash(toy_D(), [EX - 1], [EX], [0])
    assert cash[0] == DIV
    assert total_simple_return(100.0, 99.0, cash)[0] == pytest.approx(0.0)  # price drop fully offset by the dividend


def test_long_opened_at_ex_date_open_receives_nothing():
    cash = entitled_cash(toy_D(), [EX], [EX], [0])  # bought at the ex-date open
    assert cash[0] == 0.0
    cash = entitled_cash(toy_D(), [EX], [EX + 2], [0])  # ... and held for days afterwards: still nothing
    assert cash[0] == 0.0
    assert total_simple_return(99.0, 99.5, cash)[0] == pytest.approx(0.5 / 99.0)


def test_long_closed_before_ex_date_receives_nothing():
    assert entitled_cash(toy_D(), [0], [EX - 1], [0])[0] == 0.0  # sold at the previous close


def test_multi_day_hold_spanning_ex_date_receives_it_once():
    assert entitled_cash(toy_D(), [0], [4], [0])[0] == DIV


# ------------------------------------------------------------------ shorts owe the dividend

def _short_pnl(entry_px, exit_px, cash):
    r = total_simple_return(entry_px, exit_px, cash)
    return simulate(np.array([[-1.0]]), np.array([[r[0]]]), 0.0).net_returns[0]


def test_short_held_across_ex_date_pays_dividend():
    cash = entitled_cash(toy_D(), [EX - 1], [EX], [0])
    # short at 100, cover at 98: price gain 2, dividend owed 1 -> +1%
    assert _short_pnl(100.0, 98.0, cash) == pytest.approx(0.01)
    assert _short_pnl(100.0, 98.0, [0.0]) == pytest.approx(0.02)  # what ignoring the dividend would wrongly give


def test_short_opened_at_ex_date_open_owes_nothing():
    cash = entitled_cash(toy_D(), [EX], [EX + 1], [0])
    assert cash[0] == 0.0
    assert _short_pnl(99.0, 98.0, cash) == pytest.approx(1.0 / 99.0)


def test_long_short_pair_dividend_nets_out():
    # long and short the same stock across the ex-date: dividend received and paid cancel
    D = toy_D()
    cash = entitled_cash(D, [EX - 1, EX - 1], [EX, EX], [0, 0])
    r = total_simple_return([100.0, 100.0], [99.0, 99.0], cash)
    res = simulate(np.array([[0.5, -0.5]]), r[None, :], 0.0)
    assert res.net_returns[0] == pytest.approx(0.0)


# ------------------------------------------------------------------ no double counting

def test_intraday_positions_never_get_cash_even_on_ex_date():
    D = toy_D()
    s = np.arange(5)
    assert np.all(entitled_cash(D, s, s, np.zeros(5, int)) == 0.0)


def test_flat_overnight_into_ex_date_gets_nothing():
    # exit at the close before the ex-date, re-enter at the ex-date open: dividend belongs to nobody in this chain
    D = toy_D()
    a = entitled_cash(D, [0], [EX - 1], [0])[0]
    b = entitled_cash(D, [EX], [4], [0])[0]
    assert a + b == 0.0


def test_two_ex_dates_both_counted_once():
    D = toy_D(8)
    D[6, 0] = 0.5
    assert entitled_cash(D, [0], [7], [0])[0] == pytest.approx(1.5)
    assert entitled_cash(D, [3], [7], [0])[0] == pytest.approx(0.5)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.floats(0, 2), min_size=3, max_size=30), st.data())
def test_chained_positions_partition_dividends_exactly(divs, data):
    """Back-to-back positions (each entry session = previous exit session) receive every dividend in
    (first entry, last exit] exactly once, however the chain is cut."""
    D = np.array(divs)[:, None]
    n = len(divs)
    cuts = sorted(set(data.draw(st.lists(st.integers(0, n - 1), min_size=2, max_size=8))))
    if len(cuts) < 2:
        return
    seg = entitled_cash(D, cuts[:-1], cuts[1:], np.zeros(len(cuts) - 1, int))
    whole = entitled_cash(D, [cuts[0]], [cuts[-1]], [0])[0]
    assert seg.sum() == pytest.approx(whole)
    assert whole == pytest.approx(D[cuts[0] + 1: cuts[-1] + 1, 0].sum())


def test_total_log_return_consistent():
    assert total_log_return(100.0, 99.0, 1.0) == pytest.approx(0.0)
    assert total_log_return(100.0, 101.0, 0.0) == pytest.approx(np.log(1.01))


def test_exit_before_entry_rejected():
    with pytest.raises(ValueError):
        entitled_cash(toy_D(), [3], [2], [0])


# ------------------------------------------------------------------ table loading and guards

def _write(tmp_path, rows):
    p = tmp_path / "d.csv"
    pl.DataFrame(rows, schema=["symbol", "ex_date", "amount_adj"], orient="row").write_csv(p)
    return p


def test_load_rejects_holdout_ex_dates(tmp_path):
    p = _write(tmp_path, [("SPY", str(config.HOLDOUT_FIRST_SESSION), 1.0)])
    with pytest.raises(HoldoutAccessError):
        load_dividends(p)


def test_load_rejects_duplicates_and_nonpositive(tmp_path):
    with pytest.raises(ValueError):
        load_dividends(_write(tmp_path, [("SPY", "2024-03-15", 1.0), ("SPY", "2024-03-15", 1.0)]))
    with pytest.raises(ValueError):
        load_dividends(_write(tmp_path, [("SPY", "2024-03-15", 0.0)]))


def test_matrix_rejects_ex_date_that_is_not_a_session():
    dates = [dt.date(2024, 3, 14), dt.date(2024, 3, 15), dt.date(2024, 3, 18)]
    df = pl.DataFrame({"symbol": ["SPY"], "ex_date": [dt.date(2024, 3, 16)], "amount_adj": [1.0]})  # a Saturday
    with pytest.raises(ValueError):
        dividend_matrix(dates, ["SPY"], df)
    ok = pl.DataFrame({"symbol": ["SPY"], "ex_date": [dt.date(2024, 3, 15)], "amount_adj": [1.0]})
    assert dividend_matrix(dates, ["SPY", "AMZN"], ok).tolist() == [[0, 0], [1.0, 0], [0, 0]]


# ------------------------------------------------------------------ the committed table

@pytest.fixture(scope="module")
def table():
    return load_dividends(DIVIDENDS_CSV)


def test_table_dates_are_dev_sessions(table):
    sess = {s.date for s in calendar.sessions(dt.date(2023, 4, 3), config.HOLDOUT_FIRST_SESSION - dt.timedelta(days=1))}
    assert set(table["ex_date"].to_list()) <= sess


def test_table_symbols_and_non_payers(table):
    syms = set(table["symbol"].to_list())
    assert syms <= set(config.SYMBOLS)
    assert {"AMZN", "TSLA"}.isdisjoint(syms)
    assert syms == set(config.SYMBOLS) - {"AMZN", "TSLA"}


def test_table_split_basis(table):
    # amounts are on the latest share basis: declared / product of later split ratios
    t = table.with_columns((pl.col("amount_declared") / pl.col("later_split_factor") - pl.col("amount_adj")).abs().alias("err"))
    assert t["err"].max() < 1e-6
    nv = table.filter((pl.col("symbol") == "NVDA") & (pl.col("ex_date") < dt.date(2024, 6, 10)))
    assert nv.height > 0 and (nv["later_split_factor"] == 10).all()


def test_table_covers_cadence(table):
    # every regular payer has at least one ex-date in each half-year it was paying (EEM is semi-annual)
    for sym, g in table.group_by("symbol"):
        d = sorted(g["ex_date"].to_list())
        gaps = np.diff([x.toordinal() for x in d])
        assert gaps.max() <= 200, (sym, gaps.max())
