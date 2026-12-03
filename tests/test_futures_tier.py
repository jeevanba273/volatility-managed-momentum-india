"""Stock-level momentum tiers from NSE data: signal, universe, legs, futures and cash returns, holdings."""
import numpy as np
import pandas as pd
import pytest

from vmm import futures_tier as FT

NO_FACTORS = pd.Series(dtype=float, index=pd.MultiIndex.from_tuples([], names=["symbol", "date"]))


def test_month_end_prices_use_the_adjustment_factors():
    cash = pd.DataFrame({"date": pd.to_datetime(["2004-01-30", "2004-02-02", "2004-02-27"]), "symbol": "ACC",
                         "close": [102.0, 51.0, 52.0]})
    f = pd.Series([0.5], index=pd.MultiIndex.from_tuples([("ACC", pd.Timestamp("2004-02-02"))],
                                                          names=["symbol", "date"]))
    p = FT.month_end_prices(cash, f)
    assert list(p.index) == list(pd.to_datetime(["2004-01-31", "2004-02-29"]))
    assert p.loc["2004-02-29", "ACC"] / p.loc["2004-01-31", "ACC"] - 1 == pytest.approx(52 / 51 - 1)


def _monthly(values):
    idx = pd.date_range("2003-01-31", periods=len(values), freq="ME")
    return pd.DataFrame({"A": values}, index=idx)


def test_signal_skips_the_last_month():
    p = _monthly([100.0 * 1.01 ** k for k in range(13)] + [50.0])  # month 14 crashes: not in its own signal
    s = FT.momentum_signal(p)
    # formed at the end of month 13 (index 12): months 2..12 (index 1..11), base = end of month 1
    assert s.iloc[12, 0] == pytest.approx(1.01 ** 11 - 1)
    assert s.iloc[13, 0] == pytest.approx(1.01 ** 11 - 1)  # formed at month 14: the crash month 14 is skipped


def test_signal_needs_ten_of_eleven_months():
    v = [100.0 * 1.01 ** k for k in range(14)]
    one_gap = _monthly(v[:5] + [np.nan] + v[6:])
    two_gaps = _monthly(v[:5] + [np.nan, np.nan] + v[7:])
    assert np.isfinite(FT.momentum_signal(one_gap).iloc[12, 0])
    assert np.isnan(FT.momentum_signal(two_gaps).iloc[12, 0])


def test_near_and_next_contracts():
    fut = pd.DataFrame({"date": pd.Timestamp("2004-01-30"), "symbol": ["ACC", "ACC", "ACC", "OLD"],
                        "expiry": pd.to_datetime(["2004-02-26", "2004-03-25", "2004-04-29", "2004-02-26"])})
    h = FT.near_next(fut, pd.Timestamp("2004-01-30"), pd.Timestamp("2004-02-29"))
    assert h.loc["ACC"].tolist() == list(pd.to_datetime(["2004-02-26", "2004-03-25"]))
    assert "OLD" not in h.index  # no contract to roll into: the stock is leaving the derivatives segment


def test_roll_day_is_the_trading_day_before_expiry():
    days = pd.to_datetime(["2004-02-24", "2004-02-25", "2004-02-26", "2004-02-27"])
    assert FT.roll_day(days, pd.Timestamp("2004-02-26")) == pd.Timestamp("2004-02-25")


def test_month_return_chains_the_near_and_next_contracts():
    days = pd.to_datetime(["2004-01-30", "2004-02-25", "2004-02-27"])
    fut = pd.DataFrame({"date": list(days) * 2, "symbol": "ACC",
                        "expiry": [pd.Timestamp("2004-02-26")] * 3 + [pd.Timestamp("2004-03-25")] * 3,
                        "settle": [100.0, 110.0, np.nan, 101.0, 112.0, 115.0]})
    con = pd.DataFrame({"near": [pd.Timestamp("2004-02-26")], "next": [pd.Timestamp("2004-03-25")]},
                       index=["ACC"])
    r = FT.rolled_returns(fut, con, days, pd.Timestamp("2004-02-25"), NO_FACTORS)
    assert (1 + r["ACC"]).prod() - 1 == pytest.approx(110.0 / 100.0 * 115.0 / 112.0 - 1)


def test_legs_are_top_and_bottom_thirty_percent():
    sig = pd.Series(np.arange(10.0), index=[f"S{i}" for i in range(10)])
    legs = FT.form_legs(sig)
    assert legs == {"W": ["S7", "S8", "S9"], "L": ["S0", "S1", "S2"]}


def test_banned_names_cannot_enter_a_leg_but_may_stay():
    sig = pd.Series(np.arange(10.0), index=[f"S{i}" for i in range(10)])
    legs = FT.form_legs(sig, banned={"S9", "S8"}, previous={"W": ["S8"], "L": []})
    assert legs["W"] == ["S7", "S8"]


def test_buy_and_hold_leg():
    r = pd.DataFrame({"A": [0.1, 0.1], "B": [0.0, -0.5]}, index=pd.to_datetime(["2004-02-02", "2004-02-03"]))
    daily, month = FT.buy_and_hold(r)
    assert daily.tolist() == pytest.approx([0.05, 0.855 / 1.05 - 1])
    assert month.to_dict() == pytest.approx({"A": 0.21, "B": -0.5})


def test_a_position_that_stops_trading_is_held_at_its_last_price():
    r = pd.DataFrame({"A": [0.1, np.nan], "B": [0.0, 0.0]}, index=pd.to_datetime(["2004-02-02", "2004-02-03"]))
    daily, month = FT.buy_and_hold(r)
    assert daily.iloc[1] == pytest.approx(0.0) and month["A"] == pytest.approx(0.1)


def test_futures_returns_remove_the_corporate_action():
    fut = pd.DataFrame({"date": pd.to_datetime(["2006-04-21", "2006-04-24"]), "symbol": "CIPLA",
                        "expiry": pd.Timestamp("2006-05-25"), "settle": [665.4, 258.65]})
    f = pd.Series([0.4], index=pd.MultiIndex.from_tuples([("CIPLA", pd.Timestamp("2006-04-24"))],
                                                          names=["symbol", "date"]))
    r = FT.contract_returns(fut, {"CIPLA": pd.Timestamp("2006-05-25")}, f)
    assert r.loc["2006-04-24", "CIPLA"] == pytest.approx(258.65 / (665.4 * 0.4) - 1)


def _last_thursday(month_end):
    d = month_end
    while d.weekday() != 3:
        d -= pd.Timedelta(days=1)
    return d


def _synthetic(n=10):
    days = pd.bdate_range("2002-12-02", "2004-03-31")
    g = {f"S{i}": 0.0002 * i for i in range(n)}  # S9 has the highest momentum
    cash = pd.concat([pd.DataFrame({"date": days, "symbol": s, "open": 100.0 * (1 + x) ** np.arange(len(days)),
                                    "close": 100.0 * (1 + x) ** np.arange(len(days))}) for s, x in g.items()])
    rows = []
    for d in days:
        me = d + pd.offsets.MonthEnd(0)
        exps = [_last_thursday(me + pd.offsets.MonthEnd(k)) for k in range(4)]
        exps = [e for e in exps if e >= d][:3]
        for s, x in g.items():
            px = 100.0 * (1 + x) ** days.get_loc(d)
            rows += [{"date": d, "symbol": s, "expiry": e, "settle": px, "open_interest": 1000.0,
                      "chg_oi": 0.0} for e in exps]
    fut = pd.DataFrame(rows)
    rf = pd.Series(0.0001, index=days)
    mkt = pd.Series(np.where(np.arange(len(days)) % 2 == 0, 0.001, -0.001), index=days)
    return cash, fut, rf, mkt


def test_build_tiers_on_a_synthetic_market():
    cash, fut, rf, mkt = _synthetic()
    out = FT.build(cash, fut, NO_FACTORS, ban=pd.DataFrame(columns=["date", "symbol"]), rf_daily=rf,
                   market_excess_daily=mkt, start="2004-01", end="2004-03", beta_window=10)
    m = out["monthly"]
    feb = pd.Timestamp("2004-02-29")
    days_feb = pd.bdate_range("2004-02-01", "2004-02-29")
    growth = lambda i: (1 + 0.0002 * i) ** len(days_feb) - 1  # noqa: E731
    w = np.mean([growth(i) for i in (7, 8, 9)])
    lo = np.mean([growth(i) for i in (0, 1, 2)])
    assert m.loc[feb, "F"] == pytest.approx(w - lo)
    rf_feb = (1.0001) ** len(days_feb) - 1
    assert m.loc[feb, "FL"] == pytest.approx(w - rf_feb)
    fut_ex = (1 + mkt.loc["2004-02"] + rf.loc["2004-02"]).prod() - 1 - rf_feb
    assert np.isfinite(out["beta"].loc[feb])
    assert m.loc[feb, "FH"] == pytest.approx(m.loc[feb, "FL"] - out["beta"].loc[feb] * fut_ex)
    h = out["holdings"]["F"]["weights"]
    assert h.loc[feb].abs().sum() == pytest.approx(2.0) and h.loc[feb, "S9"] == pytest.approx(1 / 3)
    assert out["holdings"]["FL"]["weights"].loc[feb].sum() == pytest.approx(1.0)
    c = out["counts"].loc[feb]
    assert (c["universe"], c["winners"], c["losers"]) == (10, 3, 3)
    d = out["daily"].loc["2004-02"]
    assert (1 + d["F"]).prod() - 1 == pytest.approx(m.loc[feb, "F"], abs=5e-4)  # daily series tracks the month


def test_ban_on_the_formation_day_keeps_a_new_winner_out():
    cash, fut, rf, mkt = _synthetic()
    ban = pd.DataFrame({"date": [pd.Timestamp("2003-12-31")] * 2, "symbol": ["S9", "S5"]})
    out = FT.build(cash, fut, NO_FACTORS, ban=ban, rf_daily=rf, market_excess_daily=mkt, start="2004-01",
                   end="2004-01", beta_window=10)
    jan = pd.Timestamp("2004-01-31")
    assert out["holdings"]["F"]["weights"].loc[jan, "S8"] == pytest.approx(0.5)
    assert out["counts"].loc[jan, "kept_out_by_ban"] == 1  # S5 is mid-ranked and would not have entered


def test_a_held_stock_banned_on_the_roll_day_cannot_be_rolled():
    # Feb 2004: the near contract expires on Thursday 26 Feb, so the roll day is 25 Feb. S9 (a winner) is in the
    # ban period that day; the exchange then allows no new position in the next contract, so the position is
    # closed at the roll and earns nothing for the rest of the month.
    cash, fut, rf, mkt = _synthetic()
    ban = pd.DataFrame({"date": [pd.Timestamp("2004-02-25")], "symbol": ["S9"]})
    kw = dict(rf_daily=rf, market_excess_daily=mkt, start="2004-01", end="2004-03", beta_window=10)
    base = FT.build(cash, fut, NO_FACTORS, ban=ban, **kw)
    out = FT.build(cash, fut, NO_FACTORS, ban=ban, ban_on_roll=True, **kw)
    feb = pd.Timestamp("2004-02-29")
    n_all = len(pd.bdate_range("2004-02-01", "2004-02-29"))
    n_to_roll = len(pd.bdate_range("2004-02-01", "2004-02-25"))
    growth = lambda i, n: (1 + 0.0002 * i) ** n - 1  # noqa: E731
    lo = np.mean([growth(i, n_all) for i in (0, 1, 2)])
    w_base = np.mean([growth(i, n_all) for i in (7, 8, 9)])
    w_ban = np.mean([growth(7, n_all), growth(8, n_all), growth(9, n_to_roll)])
    assert base["monthly"].loc[feb, "F"] == pytest.approx(w_base - lo)  # by default the ban on the roll is ignored
    assert out["monthly"].loc[feb, "F"] == pytest.approx(w_ban - lo)
    assert base["counts"].loc[feb, "held_banned_on_roll_day"] == 1 and out["counts"].loc[feb, "held_banned_on_roll_day"] == 1


def test_dividends_add_to_the_cash_winners_but_not_to_the_futures_book():
    cash, fut, rf, mkt = _synthetic()
    kw = dict(ban=pd.DataFrame(columns=["date", "symbol"]), rf_daily=rf, market_excess_daily=mkt, start="2004-01",
              end="2004-03", beta_window=10)
    y = pd.Series([0.03], index=pd.MultiIndex.from_tuples([(pd.Timestamp("2004-02-10"), "S9")], names=["date", "symbol"]))
    base = FT.build(cash, fut, NO_FACTORS, **kw)
    out = FT.build(cash, fut, NO_FACTORS, dividend_yields=y, **kw)
    feb = pd.Timestamp("2004-02-29")
    n_all = len(pd.bdate_range("2004-02-01", "2004-02-29"))
    g = lambda i: (1 + 0.0002 * i) ** n_all - 1  # noqa: E731
    # total return on the ex-date: the price return plus the dividend over the previous close
    s9 = (1 + 0.0018) ** (n_all - 1) * (1 + 0.0018 + 0.03) - 1
    rf_feb = (1.0001) ** n_all - 1
    assert out["monthly"].loc[feb, "FL"] == pytest.approx(np.mean([g(7), g(8), s9]) - rf_feb)
    assert out["monthly"].loc[feb, "F"] == pytest.approx(base["monthly"].loc[feb, "F"])  # futures prices net of it


def test_buy_and_hold_with_weights():
    r = pd.DataFrame({"A": [0.1], "B": [-0.1]}, index=pd.to_datetime(["2004-02-02"]))
    daily, _ = FT.buy_and_hold(r, pd.Series({"A": 0.75, "B": 0.25}))
    assert daily.iloc[0] == pytest.approx(0.05)


def test_value_weighted_legs_use_traded_value_in_the_formation_month():
    cash, fut, rf, mkt = _synthetic()
    cash["value"] = cash["symbol"].str[1:].astype(float) + 1.0  # S9 trades the most
    out = FT.build(cash, fut, NO_FACTORS, ban=pd.DataFrame(columns=["date", "symbol"]), rf_daily=rf,
                   market_excess_daily=mkt, start="2004-01", end="2004-02", beta_window=10, weighting="value")
    w = out["holdings"]["F"]["weights"].loc["2004-02-29"]
    assert w[["S7", "S8", "S9"]].tolist() == pytest.approx([8 / 27, 9 / 27, 10 / 27])
    assert w[["S0", "S1", "S2"]].tolist() == pytest.approx([-1 / 6, -2 / 6, -3 / 6])



def test_leg_returns_split_the_long_short_book():
    idx = pd.to_datetime(["2009-05-31"])
    w = pd.DataFrame({"A": [0.5], "B": [0.5], "C": [-0.5], "D": [-0.5]}, index=idx)
    r = pd.DataFrame({"A": [0.2], "B": [0.3], "C": [0.6], "D": [0.8], "E": [9.0]}, index=idx)
    legs = FT.leg_returns(w, r)
    assert legs.loc["2009-05-31", "winners"] == pytest.approx(0.25)
    assert legs.loc["2009-05-31", "losers"] == pytest.approx(-0.70)  # minus the losers' return: the short side
    assert legs.sum(axis=1).iloc[0] == pytest.approx(0.25 - 0.70)
