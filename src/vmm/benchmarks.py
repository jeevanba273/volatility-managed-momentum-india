"""Benchmark rules from the Indian literature run on this paper's data.

Singh, Walia, Panda and Gupta (2022, FIIB Business Review 11(3), 347-358) compare the lagged one-month market
return with the lagged 24-month market return. If the 24-month move is the larger, the month is normal and both
legs are held; otherwise the month is abnormal, and only the winners are held after a rise (bullish) and only the
losers are shorted after a fall (bearish). The paper does not say whether the 24-month return is compared as a
cumulative return or per month; "per_month" (the 24-month return divided by 24) is the reading under which their
rule avoids the April-May 2009 rebound, as their reported drawdowns imply; "cumulative" is the literal one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def market_state(market_m: pd.Series, compare: str = "per_month") -> pd.Series:
    """State for month t ("both", "long" or "short") from market returns up to month t-1, labelled t."""
    if compare not in ("per_month", "cumulative"):
        raise ValueError(f"unknown comparison {compare!r}")
    m = market_m.dropna()
    r1 = m
    r24 = (1.0 + m).rolling(24, min_periods=24).apply(np.prod, raw=True) - 1.0
    scale = 24.0 if compare == "per_month" else 1.0
    normal = (r24 / scale).abs() >= r1.abs()
    state = pd.Series(np.where(normal, "both", np.where(r1 > 0, "long", "short")), index=m.index)
    state = state.where(r24.notna())
    state.index = state.index + pd.offsets.MonthEnd(1)  # known at the end of t-1, used in t
    return state.dropna()


def leg_switching(winners_m: pd.Series, losers_m: pd.Series, rf_m: pd.Series, state: pd.Series) -> pd.DataFrame:
    """Monthly excess return of holding both legs (winners minus losers), the winners only (minus cash) or a short
    position in the losers only (cash minus losers), with the number of legs held and the legs opened or closed
    when the state changes (each counts one unit of a leg traded)."""
    D = pd.concat([winners_m.rename("W"), losers_m.rename("L"), rf_m.rename("rf"), state.rename("s")],
                  axis=1).dropna()
    long_ = D["s"].isin(["both", "long"]).astype(float)
    short = D["s"].isin(["both", "short"]).astype(float)
    gross = long_ * (D["W"] - D["rf"]) + short * (D["rf"] - D["L"])
    switch = (long_.diff().abs() + short.diff().abs()).fillna(0.0)
    return pd.DataFrame({"gross": gross, "switch": switch, "legs": (long_ + short).astype(int), "state": D["s"]})
