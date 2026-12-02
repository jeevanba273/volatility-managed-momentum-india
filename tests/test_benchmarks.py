"""Singh, Walia, Panda and Gupta (2022, FIIB Business Review) market-state rule as a benchmark."""
import numpy as np
import pandas as pd
import pytest

from vmm import benchmarks as B

IDX = pd.date_range("2007-01-31", periods=30, freq="ME")


def _market(last, cum24):
    """Monthly market returns whose last month is `last` and whose 24 months up to it compound to `cum24`."""
    r = np.full(30, np.nan)
    r[-24:] = (1 + cum24) ** (1 / 24) - 1
    r[-1] = last
    r[-24:-1] = ((1 + cum24) / (1 + last)) ** (1 / 23) - 1
    return pd.Series(r, index=IDX)


def test_states_use_lagged_market_returns():
    m = _market(0.17, -0.25)  # a rebound month after a two-year fall, like April 2009
    nxt = IDX[-1] + pd.offsets.MonthEnd(1)
    per_month = B.market_state(m, compare="per_month")
    cumulative = B.market_state(m, compare="cumulative")
    assert per_month.loc[nxt] == "long"     # 17% is larger than the 24-month fall expressed per month
    assert cumulative.loc[nxt] == "both"    # but smaller than the 24-month fall itself
    down = B.market_state(_market(-0.12, 0.30), compare="per_month")
    assert down.loc[nxt] == "short"
    calm = B.market_state(_market(0.001, 0.30), compare="per_month")
    assert calm.loc[nxt] == "both"


def test_leg_switching_returns_and_trades():
    idx = pd.date_range("2009-01-31", periods=3, freq="ME")
    W = pd.Series([0.05, 0.10, 0.02], index=idx)
    L = pd.Series([0.08, 0.30, -0.01], index=idx)
    rf = pd.Series(0.005, index=idx)
    state = pd.Series(["both", "long", "short"], index=idx)
    out = B.leg_switching(W, L, rf, state)
    assert out["gross"].tolist() == pytest.approx([0.05 - 0.08, 0.10 - 0.005, 0.005 + 0.01])
    # positions per leg (long, short): (1,1) -> (1,0) -> (0,1); a switch trades the leg opened or closed
    assert out["switch"].tolist() == pytest.approx([0.0, 1.0, 2.0])
    assert out["legs"].tolist() == [2, 1, 1]
