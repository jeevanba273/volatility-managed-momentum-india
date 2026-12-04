from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vmm import costs as C

ROOT = Path(__file__).parents[1]

FIX = """effective_date,instrument,side,charge,rate,source,confidence
2004-10-01,equity_delivery,both,stt,0.00075,Finance (No. 2) Act 2004,VERIFIED
2006-06-01,equity_delivery,both,stt,0.00125,Finance Act 2006,VERIFIED
2020-07-01,equity_delivery,buy,stamp_duty,0.00015,Indian Stamp Act amendment,VERIFIED
2004-10-01,equity_futures,sell,stt,0.0001,Finance (No. 2) Act 2004,VERIFIED
"""


@pytest.fixture
def sched(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text(FIX)
    return C.cost_schedule(p)


def test_schedule_columns(sched):
    assert list(sched.columns) == ["effective_date", "instrument", "side", "charge", "rate", "source", "confidence"]
    assert sched.effective_date.dtype.kind == "M"


def test_statutory_one_way_uses_latest_rate(sched):
    # 2005: delivery STT 0.075% on both sides -> one-way 0.075%
    assert C.statutory_one_way(sched, pd.Timestamp("2005-01-31"), "equity_delivery") == pytest.approx(0.00075)
    # 2021: STT 0.125% both sides + stamp 0.015% on buys -> one-way 0.125% + 0.0075%
    assert C.statutory_one_way(sched, pd.Timestamp("2021-01-31"), "equity_delivery") == pytest.approx(0.00125 + 0.000075)
    # futures: STT on sells only -> one-way half of it
    assert C.statutory_one_way(sched, pd.Timestamp("2021-01-31"), "equity_futures") == pytest.approx(0.00005)
    # before STT existed -> zero
    assert C.statutory_one_way(sched, pd.Timestamp("2000-01-31"), "equity_delivery") == 0.0


def test_one_way_cost_floor(sched):
    scen = {"tier3": {"low": 0.0005, "mid": 0.0010, "high": 0.0020}}
    # statutory delivery cost in 2021 (0.1325%) exceeds the tier-3 'low' scenario (0.05%)
    assert C.one_way_cost("tier3_long", "low", pd.Timestamp("2021-01-31"), scen, sched) == pytest.approx(0.001325)
    assert C.one_way_cost("tier3_long", "high", pd.Timestamp("2021-01-31"), scen, sched) == pytest.approx(0.0020)


def test_monthly_cost_series(sched):
    scen = {"tier1": {"low": 0.0015, "mid": 0.0030, "high": 0.0050}}
    idx = pd.date_range("2004-01-31", periods=3, freq="ME")
    s = C.cost_series("tier1", "mid", idx, scen, sched)
    assert list(s.index) == list(idx) and (s == 0.0030).all()


@pytest.mark.skipif(not (ROOT / "configs" / "cost_schedule.csv").exists(), reason="schedule not yet added")
def test_real_schedule_has_sources_and_dates():
    s = C.cost_schedule(ROOT / "configs" / "cost_schedule.csv")
    assert len(s) > 5
    assert s.source.str.len().gt(5).all()
    assert s.effective_date.notna().all()
    assert s.rate.between(0, 0.01).all()


def test_futures_roll_is_traded_every_month():
    from vmm import portfolio as P
    idx = pd.date_range("2010-01-31", periods=4, freq="ME")
    w = pd.Series([1.0, 1.5, 1.5, 0.5], index=idx)
    tv2 = P.traded_value(w, "tier2", 0.18)
    assert np.allclose(tv2["roll"], 4 * w.abs())  # both legs closed and reopened at the roll
    tvh = P.traded_value(w, "tier3_hedged", 0.18, hedge_beta=pd.Series(0.9, index=idx))
    assert np.allclose(tvh["roll"], 2 * 0.9 * w.abs())  # the index-futures hedge rolls too
    assert (P.traded_value(w, "tier1", 0.18)["roll"] == 0).all()
    g = pd.Series(0.01, index=idx)
    net = P.managed_net(g, tv2, 0.001, 0.0002, roll_cost=0.0002)
    assert np.allclose(net, g - 0.001 * tv2["main"] - 0.0002 * tv2["roll"])


def test_statutory_rate_is_taken_at_the_trade_date():
    sched = pd.DataFrame({"effective_date": pd.to_datetime(["1993-10-01", "2004-10-01"]),
                          "instrument": "equity_delivery", "side": "both", "charge": "stt", "rate": [0.0, 0.001],
                          "source": "x", "confidence": "VERIFIED"})
    scen = {"tier1": {"mid": 0.0}}
    months = pd.DatetimeIndex(["2004-10-31", "2004-11-30"])
    s = C.cost_series("tier1", "mid", months, scen, sched)
    assert s.iloc[0] == 0.0  # October's position is set at the close of 30 September, before the tax
    assert s.iloc[1] == pytest.approx(0.001)


def test_additive_costs_option():
    sched = pd.DataFrame({"effective_date": pd.to_datetime(["1993-10-01"]), "instrument": "equity_delivery",
                          "side": "both", "charge": "stt", "rate": [0.001], "source": "x", "confidence": "VERIFIED"})
    scen = {"tier1": {"mid": 0.003}}
    d = pd.Timestamp("2010-05-31")
    assert C.one_way_cost("tier1", "mid", d, scen, sched) == pytest.approx(0.003)
    assert C.one_way_cost("tier1", "mid", d, scen, sched, combine="add") == pytest.approx(0.004)


def test_measured_cost_adds_the_half_spread_to_the_charges_and_falls_back_where_none_is_measured():
    months = pd.date_range("2010-11-30", periods=3, freq="ME")
    stat = pd.Series([0.0001, 0.0001, 0.0002], index=months)
    half = pd.Series([0.0003, 0.0004], index=months[1:])  # nothing measured in the first month
    fallback = pd.Series(0.001, index=months)
    out = C.with_measured_spread(stat, half, fallback)
    assert out.tolist() == pytest.approx([0.001, 0.0004, 0.0006])
