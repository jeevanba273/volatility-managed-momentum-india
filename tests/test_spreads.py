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


def _three_days():
    # two two-day estimates in one month: one positive, one negative
    days = pd.bdate_range("2020-01-01", periods=3)
    return pd.DataFrame({"date": days, "symbol": "A", "high": [101.0, 111.0, 112.0], "low": [99.0, 109.0, 110.0],
                         "close": [101.0, 109.0, 111.0]})


def test_abdi_ranaldo_averaged_first_truncates_only_the_monthly_mean():
    df = _three_days()
    c = np.log(df["close"].to_numpy())
    eta = 0.5 * (np.log(df["high"].to_numpy()) + np.log(df["low"].to_numpy()))
    s2 = 4 * (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    assert s2.min() < 0 < s2.max()
    got = spreads.monthly_abdi_ranaldo(df, by=["symbol"], clip_two_day=False).iloc[0]
    assert got == pytest.approx(np.sqrt(max(s2.mean(), 0.0)))
    assert got <= spreads.monthly_abdi_ranaldo(df, by=["symbol"]).iloc[0]


def test_corwin_schultz_averaged_first_is_never_above_the_clipped_version():
    rng = np.random.default_rng(3)
    n = 40
    days = pd.bdate_range("2020-01-01", periods=n)
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    df = pd.DataFrame({"date": days, "symbol": "A", "high": mid * 1.01, "low": mid * 0.99, "close": mid})
    clipped = spreads.monthly(df, by=["symbol"])
    averaged = spreads.monthly(df, by=["symbol"], clip_two_day=False)
    assert (averaged <= clipped + 1e-12).all() and (averaged >= 0).all()


def test_noise_simulation_recovers_a_spread_without_volatility_and_shows_the_clipping_bias():
    calm = spreads.simulate_estimators(daily_vol=1e-6, spread=0.004, months=40, seed=1)
    assert calm["ar_averaged"] == pytest.approx(0.004, rel=0.1)
    noisy = spreads.simulate_estimators(daily_vol=0.02, spread=0.0, months=60, seed=1)
    assert noisy["ar_clipped"] > noisy["ar_averaged"] >= 0.0
    assert noisy["cs_clipped"] > noisy["cs_averaged"] >= 0.0


def _bars(times, high, low, close):
    idx = pd.to_datetime(["2020-03-31 " + t for t in times]).tz_localize("Asia/Kolkata")
    return pd.DataFrame({"date": idx, "open": close, "high": high, "low": low, "close": close, "volume": 1})


def test_intraday_abdi_ranaldo_uses_consecutive_bars_inside_the_window_only():
    b = _bars(["14:59", "15:00", "15:01", "15:02"], [101.0, 100.2, 100.6, 100.4], [99.0, 99.8, 99.9, 99.7],
              [100.0, 100.1, 100.0, 100.3])
    c, eta = np.log(b["close"]), 0.5 * (np.log(b["high"]) + np.log(b["low"]))
    s2 = [4 * (c[i] - eta[i]) * (c[i] - eta[i + 1]) for i in (1, 2)]  # pairs 15:00-15:01 and 15:01-15:02
    assert spreads.intraday_abdi_ranaldo(b, "15:00", "15:30") == pytest.approx(np.sqrt(max(np.mean(s2), 0.0)))


def test_intraday_abdi_ranaldo_recovers_a_known_spread_from_bid_ask_bounce():
    rng = np.random.default_rng(3)
    est = []
    for _ in range(200):  # 200 stock-days of 30 one-minute bars, 20 trades a minute
        mid = 100 * np.exp(np.cumsum(rng.normal(0, 0.0001, 600)))
        px = mid * (1 + 0.0005 * rng.choice([-1, 1], 600))  # full spread 0.10%
        m = px.reshape(30, 20)
        times = [f"15:{i:02d}" for i in range(30)]
        est.append(spreads.intraday_abdi_ranaldo(_bars(times, m.max(1), m.min(1), m[:, -1]), "15:00", "15:30"))
    assert np.median(est) == pytest.approx(0.001, rel=0.35)


def test_intraday_abdi_ranaldo_is_missing_without_two_bars_in_the_window():
    b = _bars(["14:00", "15:00"], [101.0, 101.0], [99.0, 99.0], [100.0, 100.0])
    assert np.isnan(spreads.intraday_abdi_ranaldo(b, "15:00", "15:30"))


def test_intraday_summary_reports_the_close_window_the_whole_day_and_activity_at_the_close():
    b = _bars(["10:00", "10:01", "15:00", "15:01", "15:02", "15:30"], [101.0, 100.5, 100.2, 100.6, 100.4, 100.3],
              [99.0, 99.5, 99.8, 99.9, 99.7, 100.3], [100.0, 100.2, 100.1, 100.0, 100.3, 100.3])
    out = spreads.intraday_summary(b)
    assert out["spread_close"] == pytest.approx(spreads.intraday_abdi_ranaldo(b, "15:00", "15:30"))
    assert out["spread_day"] == pytest.approx(spreads.intraday_abdi_ranaldo(b, "09:30", "15:30"))
    assert out["bars_close"] == 3 and out["volume_close"] == 3
