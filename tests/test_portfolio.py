import numpy as np
import pandas as pd
import pytest

from vmm import portfolio as P

IDX = pd.date_range("2020-01-31", periods=4, freq="ME")


def test_managed_gross_financing():
    g = P.managed_gross(pd.Series([0.02], index=IDX[:1]), pd.Series([1.5], index=IDX[:1]), spread_ann=0.01)
    assert g.iloc[0] == pytest.approx(0.03 - 0.5 * 0.01 / 12)


def test_managed_gross_no_financing_below_one():
    g = P.managed_gross(pd.Series([0.02], index=IDX[:1]), pd.Series([0.5], index=IDX[:1]), spread_ann=0.01)
    assert g.iloc[0] == pytest.approx(0.01)


def test_traded_value_long_short():
    # one-way turnover 0.75 per leg: sell 0.75 and buy 0.75 on each of two legs -> 3.0 traded per unit of w
    tv = P.traded_value(pd.Series(1.0, index=IDX), "tier1", base_turnover=0.75)
    assert list(tv.columns) == ["main", "hedge", "roll"] and (tv.roll == 0).all()  # cash-market tier: no futures roll
    np.testing.assert_allclose(tv.main.to_numpy(), 3.0)
    assert (tv.hedge == 0).all()


def test_traded_value_includes_scaling():
    w = pd.Series([1.0, 1.5, 1.5, 1.0], index=IDX)
    tv = P.traded_value(w, "tier2", base_turnover=0.0)
    np.testing.assert_allclose(tv.main.to_numpy(), [0.0, 1.0, 0.0, 1.0])


def test_traded_value_tier3_hedge_leg():
    w = pd.Series([1.0, 2.0, 2.0, 2.0], index=IDX)
    beta = pd.Series([1.0, 1.0, 1.2, 1.2], index=IDX)
    tv = P.traded_value(w, "tier3_hedged", base_turnover=0.5, hedge_beta=beta)
    np.testing.assert_allclose(tv.main.to_numpy(), [1.0, 3.0, 2.0, 2.0])
    np.testing.assert_allclose(tv.hedge.to_numpy(), [0.0, 1.0, 0.4, 0.0])


def test_net_subtracts_cost():
    gross = pd.Series([0.02, 0.01], index=IDX[:2])
    tv = pd.DataFrame({"main": [1.0, 2.0], "hedge": [0.0, 1.0]}, index=IDX[:2])
    net = P.managed_net(gross, tv, cost=0.001, hedge_cost=0.0002)
    np.testing.assert_allclose(net.to_numpy(), [0.02 - 0.001, 0.01 - 0.002 - 0.0002])


def test_breakeven_root():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2000-01-31", periods=240, freq="ME")
    gu = pd.Series(rng.normal(0.01, 0.05, 240), index=idx)
    gm = 0.7 * gu + 0.002 + pd.Series(rng.normal(0, 0.005, 240), index=idx)
    tu = pd.Series(1.5, index=idx)
    tm = pd.Series(2.5, index=idx)
    c = P.breakeven_cost(gm, gu, tm, tu)
    sr = lambda x: x.mean() / x.std()  # noqa: E731
    assert 0 < c < 0.05
    assert sr(gm - c * tm) == pytest.approx(sr(gu - c * tu), abs=1e-6)


def test_breakeven_never_worse_returns_inf():
    idx = pd.date_range("2000-01-31", periods=60, freq="ME")
    rng = np.random.default_rng(1)
    gu = pd.Series(rng.normal(0.0, 0.05, 60), index=idx)
    gm = gu + 0.05  # far better even at 5% costs
    assert P.breakeven_cost(gm, gu, pd.Series(1.0, index=idx), pd.Series(1.0, index=idx)) == np.inf


def _holdings(rows_a, rows_r):
    idx = pd.to_datetime(["2009-01-31", "2009-02-28"])
    return {"weights": pd.DataFrame(rows_a, index=idx).fillna(0.0), "returns": pd.DataFrame(rows_r, index=idx)}


def test_stock_holdings_trade_the_difference_from_the_drifted_book():
    h = _holdings([{"A": 0.5, "B": 0.5}, {"A": 0.5, "C": 0.5}], [{"A": 0.1, "B": -0.1}, {"A": 0.0, "C": 0.0}])
    w = pd.Series([1.0, 2.0], index=h["weights"].index)
    tv = P.traded_value(w, "FL", 0.18, holdings=h)
    # February: the drifted book A 0.55, B 0.45 becomes A 1.0, C 1.0
    assert tv["main"].tolist() == pytest.approx([0.0, 0.45 + 0.45 + 1.0])
    assert tv["roll"].tolist() == [0.0, 0.0]


def test_futures_holdings_trade_at_month_end_and_roll_the_book_before_expiry():
    h = _holdings([{"A": 0.5, "B": -0.5}, {"A": 0.5, "B": -0.5}], [{"A": 0.1, "B": 0.2}, {"A": 0.0, "B": 0.0}])
    w = pd.Series([1.0, 1.5], index=h["weights"].index)
    tv = P.traded_value(w, "F", 0.18, holdings=h)
    # February: drifted book A 0.55, B -0.6 becomes A 0.75, B -0.75 in the near-month contract
    assert tv["main"].tolist() == pytest.approx([0.0, 0.2 + 0.15])
    # the whole book is rolled into the next contract on the day before expiry: 2 x gross exposure
    assert tv["roll"].tolist() == pytest.approx([2.0 * 1.0, 2.0 * 1.5])


def test_cost_multiplier_to_zero_sharpe_scales_every_cost_paid():
    g = pd.Series([0.02, -0.01, 0.015, 0.005] * 30)
    net = g - pd.Series([0.002, 0.001, 0.003, 0.002] * 30)  # costs actually paid: trades, rolls, hedge
    k = P.cost_multiplier_zero(g, net)
    assert k == pytest.approx(g.mean() / 0.002)
    assert (g - k * (g - net)).mean() == pytest.approx(0.0, abs=1e-12)


def test_cost_multiplier_where_managed_and_unmanaged_sharpe_ratios_meet():
    rng = np.random.default_rng(4)
    gu = pd.Series(rng.normal(0.006, 0.05, 240))
    gm = 0.6 * gu + pd.Series(rng.normal(0.003, 0.01, 240))
    nu, nm = gu - 0.001, gm - 0.003
    k = P.cost_multiplier_breakeven(gm, nm, gu, nu)
    sr = lambda x: x.mean() / x.std()  # noqa: E731
    assert sr(gm - k * (gm - nm)) == pytest.approx(sr(gu - k * (gu - nu)), abs=1e-8)
