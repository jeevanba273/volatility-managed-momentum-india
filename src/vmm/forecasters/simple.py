"""Rolling realised variance (Barroso and Santa-Clara 2015) and EWMA forecasters."""
from __future__ import annotations

import numpy as np
import pandas as pd

from vmm.forecasters import Forecaster
from vmm.variance import as_forecast

DAYS_PER_MONTH = 21


def rolling_rv(window: int) -> Forecaster:
    """21 x mean of squared daily returns over the last `window` trading days (full window required)."""
    def f(r: pd.Series) -> pd.Series:
        x = r.dropna()
        state = DAYS_PER_MONTH * (x ** 2).rolling(window, min_periods=window).mean()
        return as_forecast(state)
    f.__name__ = f"rv{window}"
    return f


def ewma_lambda(halflife_months: float) -> float:
    """Daily decay whose half-life is halflife_months x 21 trading days."""
    return 0.5 ** (1.0 / (DAYS_PER_MONTH * halflife_months))


def ewma_daily_variance(r: pd.Series, lam: float) -> pd.Series:
    """sigma2_d = lam * sigma2_{d-1} + (1 - lam) * r_d^2, started at the mean of the first 21 squared returns."""
    x = r.dropna().to_numpy()
    s2 = np.empty_like(x)
    prev = float(np.mean(x[:DAYS_PER_MONTH] ** 2))
    for i, v in enumerate(x):
        prev = lam * prev + (1.0 - lam) * v * v
        s2[i] = prev
    return pd.Series(s2, index=r.dropna().index)


def ewma(halflife_months: float) -> Forecaster:
    """21 x the EWMA daily variance at month-end."""
    lam = ewma_lambda(halflife_months)

    def f(r: pd.Series) -> pd.Series:
        return as_forecast(DAYS_PER_MONTH * ewma_daily_variance(r, lam))
    f.__name__ = f"ewma{halflife_months:g}"
    return f
