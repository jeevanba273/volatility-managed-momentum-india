from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vmm import tiers
from vmm.data import iima

REAL = Path(__file__).parents[1] / "data" / "raw" / "iima" / "2025-12"


def _frames(n=600, seed=0):
    idx = pd.bdate_range("2010-01-01", periods=n)
    rng = np.random.default_rng(seed)
    legs = pd.DataFrame(rng.normal(0.0005, 0.01, (n, 4)), index=idx, columns=["WB", "WS", "LB", "LS"])
    wml = 0.5 * ((legs.WS - legs.LS) + (legs.WB - legs.LB))
    f = pd.DataFrame({"SMB": 0.0, "HML": 0.0, "WML": wml, "MF": rng.normal(0.0003, 0.01, n), "RF": 0.0002}, index=idx)
    return f, legs


@pytest.mark.skipif(not REAL.exists(), reason="pinned data not downloaded")
def test_units_realistic_on_real_file():
    f = iima.load_factors(REAL / "2025-12_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv")
    legs = iima.load_legs(REAL / "2025-12_Size_Momentum_Portfolio_Returns_Daily_SurvivorshipBiasAdjusted.csv")
    t = tiers.tier_daily(f, legs)
    assert 0.003 < t.tier1.std() < 0.03


def test_tier_columns_and_definitions():
    f, legs = _frames()
    t = tiers.tier_daily(f, legs)
    assert list(t.columns) == ["tier1", "tier2", "tier3_long", "tier3_hedged"]
    pd.testing.assert_series_equal(t.tier1, f.WML, check_names=False)
    pd.testing.assert_series_equal(t.tier2, legs.WB - legs.LB, check_names=False)
    pd.testing.assert_series_equal(t.tier3_long, legs.WB - f.RF, check_names=False)


def test_missing_leg_days_are_nan_in_leg_tiers_only():
    f, legs = _frames()
    legs = legs.drop(legs.index[100:105])
    t = tiers.tier_daily(f, legs)
    assert t.tier1.iloc[100:105].notna().all()
    assert t.tier2.iloc[100:105].isna().all() and t.tier3_long.iloc[100:105].isna().all()


def test_tier_daily_drops_na_first_row():
    fix = Path(__file__).parent / "fixtures"
    f = iima.load_factors(fix / "iima_daily_small.csv")
    legs = iima.load_legs(fix / "iima_legs_small.csv")
    t = tiers.tier_daily(f, legs)
    assert t.index[0] == pd.Timestamp("1993-10-04")
    assert t.tier1.notna().all()


def test_rolling_beta_monthly_index_and_value():
    idx = pd.bdate_range("2010-01-01", "2011-12-31")
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    y = 1.5 * x
    b = tiers.rolling_beta(y, x, window=252)
    # value for a month equals the slope estimated on the 252 days ending at the previous month-end
    assert b.loc["2011-06-30"] == pytest.approx(1.5)
    assert b.index.is_monotonic_increasing and b.index[0] > idx[0]


def test_hedged_beta_uses_past_only():
    idx = pd.bdate_range("2010-01-01", "2012-12-31")
    rng = np.random.default_rng(2)
    mkt = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    beta_true = pd.Series(1.0, index=idx)
    beta_true.loc["2012-06-01":] = 2.0  # break on the first trading day of June 2012
    wb_ex = beta_true * mkt
    f = pd.DataFrame({"SMB": 0.0, "HML": 0.0, "WML": 0.0, "MF": mkt, "RF": 0.0}, index=idx)
    legs = pd.DataFrame({"WB": wb_ex, "WS": 0.0, "LB": 0.0, "LS": 0.0}, index=idx)
    b = tiers.rolling_beta(wb_ex, mkt, window=252)
    assert b.loc["2012-06-30"] == pytest.approx(1.0, abs=1e-9)  # June hedge uses data to end of May only
    t = tiers.tier_daily(f, legs)
    june = t.tier3_hedged.loc["2012-06-01":"2012-06-29"]
    np.testing.assert_allclose(june.to_numpy(), (wb_ex - 1.0 * mkt).loc[june.index].to_numpy(), atol=1e-12)


def test_buy_and_hold_monthly_tiers():
    idx = pd.bdate_range("2000-01-03", "2000-02-29")
    n = len(idx)
    legs = pd.DataFrame({"WB": 0.01, "WS": 0.02, "LB": -0.01, "LS": 0.03}, index=idx)
    f = pd.DataFrame({"SMB": 0.0, "HML": 0.0, "WML": 0.5 * ((legs.WS - legs.LS) + (legs.WB - legs.LB)),
                      "MF": 0.002, "RF": 0.0002}, index=idx)
    m = tiers.tier_monthly(f, legs, market_excess=f.MF, beta=pd.Series(1.0, index=pd.DatetimeIndex(
        ["2000-01-31", "2000-02-29"])))
    jan = idx[idx.month == 1]
    comp = lambda r: (1 + r) ** len(jan) - 1  # noqa: E731
    wb, ws, lb, ls = comp(0.01), comp(0.02), comp(-0.01), comp(0.03)
    assert m.loc["2000-01-31", "tier1"] == pytest.approx(0.5 * ((ws - ls) + (wb - lb)))
    assert m.loc["2000-01-31", "tier2"] == pytest.approx(wb - lb)
    assert m.loc["2000-01-31", "tier3_long"] == pytest.approx(wb - comp(0.0002))
    assert m.loc["2000-01-31", "tier3_hedged"] == pytest.approx(wb - comp(0.0002) - 1.0 * (comp(0.0022) - comp(0.0002)))
    # the daily-rebalanced factor compounds the daily difference instead, which differs
    assert m.loc["2000-01-31", "tier1"] != pytest.approx(comp(f.WML.iloc[0]))


def test_buy_and_hold_month_with_missing_leg_day():
    idx = pd.bdate_range("2000-01-03", "2000-02-29")
    legs = pd.DataFrame({"WB": 0.01, "WS": 0.02, "LB": -0.01, "LS": 0.03}, index=idx)
    legs.loc[idx[5], "LB"] = np.nan
    f = pd.DataFrame({"SMB": 0.0, "HML": 0.0, "WML": 0.001, "MF": 0.002, "RF": 0.0002}, index=idx)
    m = tiers.tier_monthly(f, legs)
    assert np.isnan(m.loc["2000-01-31", "tier2"])  # cannot be held without its loser leg
    assert np.isfinite(m.loc["2000-01-31", "tier3_long"])  # winners only
    assert m.loc["2000-01-31", "tier1"] == pytest.approx((1.001) ** len(idx[idx.month == 1]) - 1)  # factor fallback


def test_traded_value_with_leg_drift():
    from vmm import portfolio as P
    i = pd.date_range("2001-01-31", periods=3, freq="ME")
    w = pd.Series([1.0, 1.0, 0.5], index=i)
    R = pd.DataFrame({"W": [0.10, -0.05, 0.0], "L": [0.30, 0.0, 0.0]}, index=i)
    tv = P.traded_value(w, "tier2", 0.0, leg_returns=R, leg_weights={"W": 1.0, "L": 1.0})
    # month 2 resets legs that drifted in month 1: |1 - 1.10| + |1 - 1.30|
    assert tv["main"].iloc[1] == pytest.approx(0.10 + 0.30)
    assert tv["main"].iloc[2] == pytest.approx(abs(0.5 - 0.95) + abs(0.5 - 1.0))
    same = P.traded_value(w, "tier2", 0.0, leg_returns=R * 0.0, leg_weights={"W": 1.0, "L": 1.0})
    assert np.allclose(same["main"], P.traded_value(w, "tier2", 0.0)["main"])  # no drift: the old formula
