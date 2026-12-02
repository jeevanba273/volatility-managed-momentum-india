"""Monthly realised variance and downside volatility from daily returns, and month-label helpers.

Convention: a monthly series is indexed by calendar month-end. A forecast for month t is labelled by month t's
calendar month-end and uses data up to the last trading day of month t-1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def month_ends(daily_index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each month present in the index."""
    s = pd.Series(daily_index, index=daily_index)
    return pd.DatetimeIndex(s.groupby(daily_index.to_period("M")).max().to_numpy())


def calendar_month_end(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.to_period("M").to_timestamp(how="end").normalize()


def next_month_label(ts: pd.Timestamp) -> pd.Timestamp:
    """Calendar month-end of the month after the month containing ts."""
    return (ts.to_period("M") + 1).to_timestamp(how="end").normalize()


def at_month_ends(daily_values: pd.Series) -> pd.Series:
    """Value on each month's last available day, labelled by that month's calendar month-end."""
    v = daily_values.dropna()
    out = v.groupby(v.index.to_period("M")).last()
    out.index = out.index.to_timestamp(how="end").normalize()
    return out


def as_forecast(daily_state: pd.Series) -> pd.Series:
    """Turn a daily series of information-set values into month-t forecasts (value at month-end t-1)."""
    m = at_month_ends(daily_state)
    m.index = [next_month_label(t) for t in m.index]
    return m


def realised_variance_monthly(r: pd.Series) -> pd.Series:
    """Sum of squared daily returns within each calendar month."""
    x = r.dropna()
    out = (x ** 2).groupby(x.index.to_period("M")).sum()
    out.index = out.index.to_timestamp(how="end").normalize()
    return out


def downside_vol_monthly(r: pd.Series, min_neg: int = 3) -> pd.Series:
    """Square root of the sum of squared negative daily returns in each month (Wang and Yan 2021).

    If a month has fewer than `min_neg` negative days, that month and the previous month are pooled.
    """
    x = r.dropna()
    per = x.index.to_period("M")
    neg_sq = (x.where(x < 0) ** 2).groupby(per).sum(min_count=1).fillna(0.0)
    n_neg = (x < 0).groupby(per).sum()
    vals = []
    for i, p in enumerate(neg_sq.index):
        s = neg_sq.iloc[i]
        if n_neg.iloc[i] < min_neg and i > 0:
            s += neg_sq.iloc[i - 1]
        vals.append(np.sqrt(s))
    out = pd.Series(vals, index=neg_sq.index.to_timestamp(how="end").normalize())
    return out
