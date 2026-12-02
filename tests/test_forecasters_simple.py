import numpy as np
import pandas as pd
import pytest

from vmm import variance as V
from vmm.forecasters import simple
from vmm.realtime import assert_realtime


def _r(n=1500, seed=0):
    idx = pd.bdate_range("2005-01-03", periods=n)
    return pd.Series(np.random.default_rng(seed).standard_t(5, n) * 0.01, index=idx)


def test_rv_monthly_sums_squares():
    r = pd.Series([0.01, -0.02], index=pd.to_datetime(["2020-01-02", "2020-01-03"]))
    rv = V.realised_variance_monthly(r)
    assert rv.index[0] == pd.Timestamp("2020-01-31") and rv.iloc[0] == pytest.approx(0.0005)


def test_month_ends_are_last_trading_days():
    idx = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-27", "2020-02-28"])
    assert list(V.month_ends(idx)) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")]


def test_downside_vol_fallback_two_months():
    jan = pd.Series([-0.01, -0.02, -0.03, 0.01], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]))
    feb = pd.Series([-0.04, -0.05, 0.02], index=pd.to_datetime(["2020-02-03", "2020-02-04", "2020-02-05"]))
    dv = V.downside_vol_monthly(pd.concat([jan, feb]))
    assert dv.loc["2020-01-31"] == pytest.approx(np.sqrt(0.0001 + 0.0004 + 0.0009))
    # February has only two negative days -> January and February together
    assert dv.loc["2020-02-29"] == pytest.approx(np.sqrt(0.0001 + 0.0004 + 0.0009 + 0.0016 + 0.0025))


def test_rolling_rv_value():
    r = pd.Series(0.01, index=pd.bdate_range("2010-01-01", periods=400))
    for w in (21, 63, 126):
        fc = simple.rolling_rv(w)(r)
        assert np.allclose(fc.to_numpy(), 21e-4)


def test_rolling_rv_counts_trading_days():
    a = pd.bdate_range("2010-01-01", "2010-12-31")
    short_month = pd.bdate_range("2011-01-03", periods=10)  # a 10-trading-day month
    idx = a.append(short_month)
    r = pd.Series(np.random.default_rng(3).normal(0, 0.01, len(idx)), index=idx)
    fc = simple.rolling_rv(126)(r)
    expected = 21 * (r.iloc[-126:] ** 2).mean()
    assert fc.loc["2011-02-28"] == pytest.approx(expected)


def test_forecast_label_is_next_month():
    r = _r()
    fc = simple.rolling_rv(21)(r)
    last_me = V.month_ends(r.index)[-1]
    assert fc.index[-1] == V.next_month_label(last_me)
    assert V.next_month_label(pd.Timestamp("2020-01-30")) == pd.Timestamp("2020-02-29")
    assert V.next_month_label(pd.Timestamp("2020-01-31")) == pd.Timestamp("2020-02-29")


def test_ewma_halflife():
    idx = pd.bdate_range("2010-01-01", periods=400)
    r = pd.Series(0.0, index=idx)
    r.iloc[100] = 0.1
    lam = simple.ewma_lambda(2)
    assert lam ** 42 == pytest.approx(0.5)
    s2 = simple.ewma_daily_variance(r, lam)
    assert s2.iloc[142] == pytest.approx(0.5 * s2.iloc[100], rel=1e-9)


def test_forecasters_are_realtime():
    r = _r()
    for fn in (simple.rolling_rv(21), simple.rolling_rv(126), simple.ewma(3)):
        assert_realtime(fn, r)


def test_assert_realtime_catches_leak():
    r = _r()

    def leaky(x: pd.Series) -> pd.Series:
        rv = V.realised_variance_monthly(x)  # month t's own variance labelled as month t: uses the future
        return rv

    with pytest.raises(AssertionError):
        assert_realtime(leaky, r)
