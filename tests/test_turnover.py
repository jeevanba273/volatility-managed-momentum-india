import numpy as np
import pandas as pd
import pytest

from vmm import turnover as T


def test_leg_turnover_full_replacement():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    h = pd.DataFrame({"A": [0.5, 0.0], "B": [0.5, 0.0], "C": [0.0, 0.5], "D": [0.0, 0.5]}, index=idx)
    assert T.leg_turnover(h).iloc[-1] == pytest.approx(1.0)


def test_leg_turnover_no_change():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    h = pd.DataFrame({"A": [0.5] * 3, "B": [0.5] * 3}, index=idx)
    assert (T.leg_turnover(h).iloc[1:] == 0).all()


def test_momentum_legs_uses_skip_month():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2018-01-31", periods=24, freq="ME")
    prices = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.05, (24, 20)), axis=0)), index=idx,
                          columns=[f"S{i}" for i in range(20)])
    legs = T.momentum_legs(prices, top=0.3, skip=1, lookback=12)
    F = idx[-1]
    p2 = prices.copy()
    p2.loc[F] = p2.loc[F] * np.linspace(0.1, 10, 20)  # change only the most recent month
    legs2 = T.momentum_legs(p2, top=0.3, skip=1, lookback=12)
    pd.testing.assert_frame_equal(legs["winners"].loc[[F]], legs2["winners"].loc[[F]])
    assert legs["winners"].loc[F].sum() == pytest.approx(1.0)
    assert (legs["winners"].loc[F] > 0).sum() == 6  # 30% of 20 stocks


def test_momentum_legs_needs_full_history():
    idx = pd.date_range("2018-01-31", periods=24, freq="ME")
    prices = pd.DataFrame(1.0, index=idx, columns=["A", "B", "C", "D"])
    prices.iloc[:20, 0] = np.nan  # A has too little history
    legs = T.momentum_legs(prices, top=0.5, skip=1, lookback=12)
    assert legs["winners"].loc[idx[-1], "A"] == 0.0 and legs["losers"].loc[idx[-1], "A"] == 0.0
