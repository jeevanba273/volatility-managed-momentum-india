import numpy as np
import pandas as pd
import pytest

from vmm.data import panel


def _cash():
    d = pd.to_datetime(["2010-01-04", "2010-01-05", "2010-01-06", "2010-01-07"])
    # a 1:2 split on 6 Jan: close halves and NSE reports the adjusted previous close (100 / 2 = 50)
    return pd.DataFrame({"date": d, "symbol": "ACC", "series": "EQ", "close": [100.0, 100.0, 51.0, 52.0],
                         "prev_close": [99.0, 100.0, 50.0, 51.0], "value": 1.0})


def test_adjustment_factor_on_ex_date_only():
    f = panel.adjustment_factors(_cash())
    assert list(f.index) == [("ACC", pd.Timestamp("2010-01-06"))]
    assert f.iloc[0] == pytest.approx(0.5)


def test_daily_returns_ignore_the_split():
    r = panel.daily_returns(_cash()).loc["ACC"]
    assert r.loc["2010-01-06"] == pytest.approx(51 / 50 - 1)  # +2%, not -49%
    assert r.loc["2010-01-05"] == pytest.approx(0.0)


def test_futures_returns_are_adjusted_with_the_cash_factor():
    d = pd.to_datetime(["2010-01-05", "2010-01-06"])
    fut = pd.DataFrame({"date": d, "symbol": "ACC", "expiry": pd.Timestamp("2010-01-28"), "settle": [101.0, 51.5],
                        "close": [101.0, 51.5], "open_interest": 1.0, "contracts": 1.0})
    factors = panel.adjustment_factors(_cash())
    r = panel.futures_return(fut, "ACC", pd.Timestamp("2010-01-28"), d[0], d[1], factors)
    assert r == pytest.approx(51.5 / (101.0 * 0.5) - 1)


def test_cross_check_against_corporate_actions():
    factors = panel.adjustment_factors(_cash())
    ca = pd.DataFrame({"symbol": ["ACC", "ACC"], "ex_date": pd.to_datetime(["2010-01-06", "2012-03-01"]),
                       "ratio": [0.5, 0.2]})
    rep = panel.cross_check(factors, ca)
    assert rep.loc[rep.ex_date == "2010-01-06", "status"].iloc[0] == "match"
    assert rep.loc[rep.ex_date == "2012-03-01", "status"].iloc[0] == "no price adjustment seen"


def _raw_cash():
    d = pd.to_datetime(["2006-04-19", "2006-04-20", "2006-04-21", "2006-04-24"])
    # Cipla-like 3:2 bonus on 24 Apr: the old files leave the previous close unadjusted
    return pd.DataFrame({"date": d, "symbol": "CIPLA", "series": "EQ", "close": [671.4, 662.3, 659.5, 259.7],
                         "prev_close": [679.8, 671.4, 662.3, 659.5], "value": 1.0})


def test_daily_returns_with_corporate_action_factors():
    f = pd.Series([0.4], index=pd.MultiIndex.from_tuples([("CIPLA", pd.Timestamp("2006-04-24"))]))
    r = panel.daily_returns(_raw_cash(), f).loc["CIPLA"]
    assert r.loc["2006-04-24"] == pytest.approx(259.7 / (659.5 * 0.4) - 1)  # about -1.6%, not -61%
    assert r.loc["2006-04-21"] == pytest.approx(659.5 / 662.3 - 1)


def test_detect_factors_finds_standard_ratios_only():
    d = pd.date_range("2004-01-01", periods=6, freq="B")
    cash = pd.DataFrame({"date": list(d) * 2, "symbol": ["AAA"] * 6 + ["BBB"] * 6, "series": "EQ",
                         "open": [100, 100, 50.2, 51, 51, 51] + [100, 100, 61, 60, 60, 60],
                         "close": [100, 100, 50.4, 51, 51, 51] + [100, 100, 61, 60, 60, 60],
                         "prev_close": [100, 100, 100, 50.4, 51, 51] + [100, 100, 100, 61, 60, 60], "value": 1.0})
    det = panel.detect_factors(cash)
    assert det.loc[("AAA", d[2])] == pytest.approx(0.5)  # 1:1 bonus or 2:1 split
    assert ("BBB", d[2]) not in det.index  # a 39% fall that matches no standard ratio is a price move


def test_detection_reads_the_opening_gap():
    d = pd.to_datetime(["2004-05-26", "2004-05-27", "2008-01-18", "2008-01-21"])
    cash = pd.DataFrame({"date": d, "symbol": ["SUNPHARMA"] * 2 + ["ESSAROIL"] * 2, "series": "EQ",
                         "open": [740.0, 382.0, 270.0, 257.0], "close": [762.25, 398.2, 270.0, 184.1],
                         "prev_close": [747.3, 762.25, 268.0, 270.0], "value": 1.0})
    det = panel.detect_factors(cash)
    assert det.loc[("SUNPHARMA", d[1])] == pytest.approx(0.5)  # opened at half, closed 4.5% away from it
    assert ("ESSAROIL", d[3]) not in det.index  # opened 5% down and fell 32% during the day: a crash


def test_detect_factors_knows_five_for_one_bonuses():
    d = pd.to_datetime(["2009-09-11", "2009-09-14"])
    cash = pd.DataFrame({"date": d, "symbol": "JINDALSTEL", "series": "EQ", "open": [3360.0, 565.0],
                         "close": [3371.4, 575.0], "prev_close": [3300.0, 3371.4], "value": 1.0})
    assert panel.detect_factors(cash).loc[("JINDALSTEL", d[1])] == pytest.approx(1 / 6)


def test_records_are_kept_only_when_the_open_confirms_them():
    d = pd.to_datetime(["2016-12-14", "2016-12-15", "2016-12-16"])
    cash = pd.DataFrame({"date": list(d) * 2, "symbol": ["ONGC"] * 3 + ["ACC"] * 3,
                         "open": [310.15, 202.8, 207.7, 100.0, 101.0, 99.0],
                         "close": [305.3, 206.45, 201.7, 100.0, 100.5, 99.5]})
    rec = pd.Series([2 / 3, 0.5], index=_ix([("ONGC", "2016-12-15"), ("ACC", "2016-12-15")]))
    out = panel.confirmed_by_open(rec, cash)
    assert list(out.index) == [("ONGC", pd.Timestamp("2016-12-15"))]  # ACC opened 1% up: no 1:1 bonus that day


def _fut(symbol, days, expiries, oi, chg, settle=1.0):
    n = len(expiries)
    return pd.DataFrame({"date": [d for d in pd.to_datetime(days) for _ in range(n)], "symbol": symbol,
                         "expiry": list(pd.to_datetime(expiries)) * len(days), "settle": settle, "close": 1.0,
                         "open_interest": oi, "chg_oi": chg, "contracts": 1.0})


def test_futures_factor_is_the_exchange_adjustment():
    # Infosys 1:1 bonus, 13 Jul 2006: NSE doubled the open interest of every contract
    fut = _fut("INFOSYSTCH", ["2006-07-12", "2006-07-13"], ["2006-07-27", "2006-08-31"],
               [2000700, 25300, 4006000, 59000], [0, 0, 4600, 8400], [3398.45, 3399.45, 1675.05, 1679.0])
    f = panel.futures_factors(fut, pd.to_datetime(["2006-07-12", "2006-07-13"]))
    assert f.loc[("INFOSYSTCH", pd.Timestamp("2006-07-13"))] == pytest.approx(0.5)


def test_futures_factor_is_one_on_a_crash_day():
    # Essar Oil fell 32% on 21 Jan 2008 with no corporate action
    fut = _fut("ESSAROIL", ["2008-01-18", "2008-01-21"], ["2008-01-31"], [22159300, 20769400], [0, -1389900])
    f = panel.futures_factors(fut, pd.to_datetime(["2008-01-18", "2008-01-21"]))
    assert f.loc[("ESSAROIL", pd.Timestamp("2008-01-21"))] == 1.0


def test_no_futures_factor_across_a_missing_day():
    fut = _fut("ACC", ["2008-01-17", "2008-01-21"], ["2008-01-31"], [1000, 2000], [0, 1000])
    f = panel.futures_factors(fut, pd.to_datetime(["2008-01-17", "2008-01-18", "2008-01-21"]))
    assert ("ACC", pd.Timestamp("2008-01-21")) not in f.index


def test_record_on_a_holiday_moves_to_the_next_trading_day():
    cash = pd.DataFrame({"date": pd.to_datetime(["2006-07-14", "2006-07-17"]), "symbol": "ACC", "close": 1.0})
    rec = pd.Series([0.5], index=pd.MultiIndex.from_tuples([("ACC", pd.Timestamp("2006-07-16"))],
                                                           names=["symbol", "ex_date"]))
    out = panel.align_to_trading_days(rec, cash)
    assert list(out.index) == [("ACC", pd.Timestamp("2006-07-17"))] and out.iloc[0] == 0.5


def _ix(pairs):
    return pd.MultiIndex.from_tuples([(s, pd.Timestamp(d)) for s, d in pairs], names=["symbol", "date"])


def test_combine_prefers_futures_then_records_then_detection():
    fut_f = pd.Series([0.5, 1.0], index=_ix([("AAA", "2007-03-01"), ("BBB", "2007-05-02")]))
    rec = pd.Series([0.5, 0.2, 0.1], index=_ix([("AAA", "2007-03-01"), ("BBB", "2007-05-02"), ("CCC", "2008-01-04")]))
    det = pd.Series([0.5, 0.5, 0.5, 0.2],
                    index=_ix([("DDD", "2004-02-02"), ("CCC", "2005-01-03"), ("CCC", "2008-01-07"), ("EEE", "2007-01-02")]))
    out = panel.combine_factors(fut_f, rec, det, detect_before=pd.Timestamp("2006-01-01"))
    got = {(r.symbol, str(r.date.date())): (r.factor, r.source) for r in out.itertuples()}
    assert got == {("AAA", "2007-03-01"): (0.5, "futures"),   # one adjustment, not two
                   ("BBB", "2007-05-02"): (0.2, "record"),    # futures change in OI is sometimes unadjusted
                   ("CCC", "2008-01-04"): (0.1, "record"),
                   ("DDD", "2004-02-02"): (0.5, "detected"),  # EEE: no detection after 2005
                   ("CCC", "2005-01-03"): (0.5, "detected")}  # CCC 2008-01-07: within 3 days of a record


def test_no_futures_factor_when_contracts_disagree():
    # ACC, 31 Jan 2003: the reported change in open interest of one contract does not match its open interest
    fut = _fut("ACC", ["2003-01-30", "2003-01-31"], ["2003-02-27", "2003-03-27"],
               [2074500, 1500, 2092500, 1500], [0, 0, -45000, 0], [142.6, 145.0, 144.25, 144.7])
    f = panel.futures_factors(fut, pd.to_datetime(["2003-01-30", "2003-01-31"]))
    assert ("ACC", pd.Timestamp("2003-01-31")) not in f.index


def test_no_futures_factor_that_the_price_does_not_show():
    # one contract implies a 3% adjustment, but the futures price did not move
    fut = _fut("ACC", ["2003-12-12", "2003-12-15"], ["2003-12-25"], [1000000, 1030000], [0, 0], [200.0, 200.4])
    f = panel.futures_factors(fut, pd.to_datetime(["2003-12-12", "2003-12-15"]))
    assert ("ACC", pd.Timestamp("2003-12-15")) not in f.index



def test_futures_reset_on_a_demerger():
    # Triveni, 3 May 2011: NSE restarted the contracts, so each reported change equals the open interest
    fut = _fut("TRIVENI", ["2011-05-02", "2011-05-03"], ["2011-05-26", "2011-06-30"],
               [2038000, 148000, 1406000, 88000], [2000, 108000, 1406000, 88000], [99.65, 99.65, 40.0, 40.0])
    cal = pd.to_datetime(["2011-05-02", "2011-05-03"])
    assert list(panel.futures_resets(fut, cal)) == [("TRIVENI", pd.Timestamp("2011-05-03"))]
    assert ("TRIVENI", pd.Timestamp("2011-05-03")) not in panel.futures_factors(fut, cal).index


def test_a_new_contract_after_expiry_is_not_a_reset():
    fut = pd.DataFrame({"date": pd.to_datetime(["2009-05-28", "2009-05-29"]), "symbol": "MRF",
                        "expiry": pd.to_datetime(["2009-05-28", "2009-06-25"]), "settle": [5000.0, 5010.0],
                        "close": 1.0, "open_interest": [800.0, 600.0], "chg_oi": [0.0, 600.0], "contracts": 1.0})
    assert len(panel.futures_resets(fut, pd.to_datetime(["2009-05-28", "2009-05-29"]))) == 0


def test_demerger_day_return_is_set_to_zero():
    # Adani Enterprises, 3 Jun 2015: the file's opening price (573.3) predates the demerger price (109.75)
    cash = pd.DataFrame({"date": pd.to_datetime(["2015-06-02", "2015-06-03"]), "symbol": "ADANIENT",
                         "open": [638.0, 573.3], "close": [637.0, 109.75]})
    f = panel.flat_factors(cash, _ix([("ADANIENT", "2015-06-03")]))
    assert f.loc[("ADANIENT", pd.Timestamp("2015-06-03"))] == pytest.approx(109.75 / 637.0)
    r = panel.daily_returns(cash.assign(prev_close=cash["close"]), f).loc["ADANIENT"]
    assert r.loc["2015-06-03"] == pytest.approx(0.0)


def test_demergers_rank_between_futures_and_records():
    # Arvind, 28 Nov 2018: the futures show 1.0 because NSE reported an unadjusted change in open interest
    fut_f = pd.Series([1.0, 0.5], index=_ix([("ARVIND", "2018-11-28"), ("DDD", "2012-01-02")]))
    dem = pd.Series([0.349, 0.9, 0.7], index=_ix([("ARVIND", "2018-11-28"), ("BBB", "2011-06-01"),
                                                 ("DDD", "2012-01-02")]))
    rec = pd.Series([0.5], index=_ix([("BBB", "2011-06-01")]))
    det = pd.Series([0.5], index=_ix([("CCC", "2004-03-01")]))
    out = panel.combine_factors(fut_f, rec, det, detect_before=pd.Timestamp("2006-01-01"), demergers=dem)
    got = {(r.symbol, str(r.date.date())): (r.factor, r.source) for r in out.itertuples()}
    assert got == {("ARVIND", "2018-11-28"): (0.349, "zero_return"), ("BBB", "2011-06-01"): (0.9, "zero_return"),
                   ("DDD", "2012-01-02"): (0.5, "futures"), ("CCC", "2004-03-01"): (0.5, "detected")}
