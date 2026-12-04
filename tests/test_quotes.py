import numpy as np
import pandas as pd
import pytest

from vmm.data import quotes as Q


def _level(price, qty):
    return {"price": price, "quantity": qty, "orders": 1}


def _resp():
    return {"NFO:ABC26DECFUT": {"last_price": 100.1, "volume": 5000,
                                "depth": {"buy": [_level(100.0, 500), _level(99.95, 700)],
                                          "sell": [_level(100.1, 400), _level(100.15, 900)]}},
            "NSE:ABC": {"last_price": 100.0, "volume": 9000,
                        "depth": {"buy": [_level(0.0, 0)], "sell": [_level(0.0, 0)]}}}


def test_one_quote_response_becomes_one_row_per_instrument_with_the_book_levels():
    t = pd.Timestamp("2026-12-04 15:00:01")
    d = Q.parse_quotes(_resp(), t)
    fut = d.set_index("instrument").loc["NFO:ABC26DECFUT"]
    assert (fut["time"], fut["bid_1"], fut["ask_1"], fut["bid_qty_1"], fut["ask_qty_2"]) == (t, 100.0, 100.1, 500, 900)
    assert np.isnan(fut["bid_3"]) and fut["last"] == 100.1 and fut["volume"] == 5000
    assert len(d) == 2


def test_quoted_half_spread_averages_valid_snapshots_only():
    snaps = pd.DataFrame({"instrument": ["X", "X", "X", "X"],
                          "bid_1": [99.9, 99.8, 0.0, 100.2], "ask_1": [100.1, 100.2, 100.1, 100.1]})
    out = Q.quoted_half_spreads(snaps)  # third row has no bid, fourth is crossed: both left out
    expected = np.mean([0.2 / 200.0, 0.4 / 200.0])
    assert out.loc["X", "half_spread"] == pytest.approx(expected) and out.loc["X", "snapshots"] == 2


def test_quoted_half_spread_is_missing_for_an_instrument_never_quoted_on_both_sides():
    snaps = pd.DataFrame({"instrument": ["Y"], "bid_1": [0.0], "ask_1": [10.0]})
    out = Q.quoted_half_spreads(snaps)
    assert np.isnan(out.loc["Y", "half_spread"]) and out.loc["Y", "snapshots"] == 0


def test_cash_window_stops_at_the_auction_while_it_ran_futures_window_does_not():
    # 3 August to 6 December 2026: continuous trading in stocks with derivatives ended at 15:15 (closing auction)
    assert Q.continuous_window("cash", pd.Timestamp("2026-12-04")) == ("15:00", "15:15")
    assert Q.continuous_window("futures", pd.Timestamp("2026-12-04")) == ("15:00", "15:30")
    assert Q.continuous_window("cash", pd.Timestamp("2026-07-31")) == ("15:00", "15:30")
    assert Q.continuous_window("cash", pd.Timestamp("2026-12-07")) == ("15:00", "15:30")


def test_quoted_half_spread_can_be_limited_to_a_time_window():
    t = pd.to_datetime(["2026-12-04 15:10:00", "2026-12-04 15:20:00"])
    snaps = pd.DataFrame({"time": t, "instrument": ["X", "X"], "bid_1": [99.9, 90.0], "ask_1": [100.1, 110.0]})
    out = Q.quoted_half_spreads(snaps, until="15:15")  # the 15:20 auction-period book is left out
    assert out.loc["X", "half_spread"] == pytest.approx(0.2 / 200.0) and out.loc["X", "snapshots"] == 1
