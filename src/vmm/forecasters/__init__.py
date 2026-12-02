"""One-month-ahead variance forecasters.

A forecaster is a callable taking daily returns and returning a monthly series: the forecast of month t's realised
variance (sum of squared daily returns), labelled by month t's calendar month-end, using data up to the last trading
day of month t-1.
"""
from typing import Callable

import pandas as pd

Forecaster = Callable[[pd.Series], pd.Series]
