"""Corwin and Schultz (2012) high-low spread estimator."""
import numpy as np
import pandas as pd
import pytest

from vmm import spreads


def _days(n):
    return pd.date_range("2010-01-04", periods=n, freq="B")


def test_a_range_that_is_all_spread_gives_the_spread():
    # constant price 100, bid 99, ask 101: the daily range is the spread itself
    idx = _days(3)
    s = spreads.corwin_schultz(pd.Series(101.0, idx), pd.Series(99.0, idx), pd.Series(100.0, idx))
    assert s.dropna().tolist() == pytest.approx([np.log(101 / 99)] * 2, rel=1e-3)


def test_negative_two_day_estimates_are_set_to_zero():
    # a large move between the two days makes the two-day range wider than the daily ranges suggest
    idx = _days(2)
    s = spreads.corwin_schultz(pd.Series([100.5, 110.5], idx), pd.Series([99.5, 109.5], idx),
                               pd.Series([100.0, 110.0], idx))
    assert s.iloc[1] == 0.0


def test_overnight_gap_is_removed_before_estimating():
    # the second day's low (109) is above the first close (100): Corwin and Schultz shift the second day's high
    # and low down by the gap (9), giving the range [100, 102]
    idx = _days(2)
    gap = spreads.corwin_schultz(pd.Series([101.0, 111.0], idx), pd.Series([99.0, 109.0], idx),
                                 pd.Series([100.0, 110.0], idx))
    shifted = spreads.corwin_schultz(pd.Series([101.0, 102.0], idx), pd.Series([99.0, 100.0], idx),
                                     pd.Series([100.0, 101.0], idx))
    assert gap.iloc[1] == pytest.approx(shifted.iloc[1])


def test_monthly_spreads_stay_within_one_contract_and_skip_days_without_trades():
    d = pd.to_datetime(["2010-01-26", "2010-01-27", "2010-01-28", "2010-01-29"])
    df = pd.DataFrame({"date": d, "symbol": "ACC",
                       "expiry": pd.to_datetime(["2010-01-28"] * 3 + ["2010-02-25"]),
                       "high": [101.0, 101.0, 0.0, 101.0], "low": [99.0, 99.0, 0.0, 99.0],
                       "close": 100.0, "contracts": [5.0, 5.0, 0.0, 5.0]})
    m = spreads.monthly(df, by=["symbol", "expiry"])
    # one valid two-day pair (26-27 Jan); 28 Jan had no trades and 29 Jan starts a new contract
    assert m.loc[(pd.Timestamp("2010-01-31"), "ACC")] == pytest.approx(np.log(101 / 99), rel=1e-3)


def test_leg_half_spreads_use_the_trading_month():
    idx = pd.to_datetime(["2010-02-28"])
    w = pd.DataFrame({"A": [0.5], "B": [-0.5], "C": [0.0]}, index=idx)
    sp = pd.Series([0.002, 0.004, 0.1, 0.5],
                   index=pd.MultiIndex.from_tuples([(pd.Timestamp("2010-01-31"), "A"), (pd.Timestamp("2010-01-31"), "B"),
                                                    (pd.Timestamp("2010-01-31"), "C"), (pd.Timestamp("2010-02-28"), "A")]))
    out = spreads.leg_half_spreads(w, sp)
    assert out.loc["2010-02-28"] == pytest.approx(0.5 * 0.003)  # A and B in January; C is not held


def test_abdi_ranaldo_recovers_the_spread_when_closes_sit_at_the_bid_or_ask():
    rng = np.random.default_rng(2)
    S, n = 0.004, 60
    days = pd.bdate_range("2020-01-01", periods=n)
    ask, bid = 100 * (1 + S / 2), 100 * (1 - S / 2)
    close = np.where(rng.random(n) < 0.5, ask, bid)
    df = pd.DataFrame({"date": days, "symbol": "A", "high": ask, "low": bid, "close": close})
    m = spreads.monthly_abdi_ranaldo(df, by=["symbol"])
    assert np.allclose(m.to_numpy(), S, rtol=1e-3)


def test_abdi_ranaldo_sets_negative_two_day_estimates_to_zero():
    days = pd.bdate_range("2020-01-01", periods=2)
    # one two-day estimate: close at the top of day 1's range, day 2's mid-range far above it, so it is negative
    df = pd.DataFrame({"date": days, "symbol": "A", "high": [101.0, 111.0], "low": [99.0, 109.0],
                       "close": [101.0, 110.0]})
    assert spreads.monthly_abdi_ranaldo(df, by=["symbol"]).iloc[0] == 0.0
