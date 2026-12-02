"""Effective bid-ask spread from daily high and low prices (Corwin and Schultz, 2012).

The daily high-low range reflects both volatility and the spread; over two days the volatility part grows with
time while the spread part does not, which identifies the spread. Two-day estimates are made on consecutive
trading days, after removing any overnight gap (if day t+1 trades entirely above or below day t's close, its high
and low are shifted by the gap); negative two-day estimates are set to zero before averaging.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_K = 3.0 - 2.0 * np.sqrt(2.0)


def _cs(h, lo, h_prev, lo_prev, c_prev):
    up = (lo - c_prev).clip(lower=0.0).fillna(0.0)    # day t+1 traded entirely above day t's close
    down = (c_prev - h).clip(lower=0.0).fillna(0.0)   # entirely below it
    h2, l2 = h - up + down, lo - up + down
    beta = np.log(h2 / l2) ** 2 + np.log(h_prev / lo_prev) ** 2
    gamma = np.log(np.maximum(h2, h_prev) / np.minimum(l2, lo_prev)) ** 2
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return s.clip(lower=0.0).where(s.notna())


def corwin_schultz(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Two-day spread estimates of one instrument, labelled by the second day (proportional, e.g. 0.002)."""
    h, lo, c = high.astype(float), low.astype(float), close.astype(float)
    return _cs(h, lo, h.shift(1), lo.shift(1), c.shift(1))


def monthly(df: pd.DataFrame, by: list[str]) -> pd.Series:
    """Mean two-day spread per (calendar month-end, symbol). Estimates are made within each `by` group (one
    instrument, such as a futures contract) on days with trades (positive high and low, and contracts or traded
    value above zero where given)."""
    d = df[(df["high"] > 0) & (df["low"] > 0)]
    for col in ("contracts", "value"):
        if col in d:
            d = d[d[col] > 0]
    d = d.sort_values(by + ["date"])
    g = d.groupby(by, sort=False)
    s = _cs(d["high"].astype(float), d["low"].astype(float), g["high"].shift(1), g["low"].shift(1),
            g["close"].shift(1))
    out = pd.DataFrame({"month": d["date"] + pd.offsets.MonthEnd(0), "symbol": d["symbol"], "spread": s}).dropna()
    return out.groupby(["month", "symbol"])["spread"].mean()


def monthly_abdi_ranaldo(df: pd.DataFrame, by: list[str]) -> pd.Series:
    """Abdi and Ranaldo (2017) spread per (calendar month-end, symbol) from close, high and low prices: two-day
    estimates 4 (c_t - eta_t)(c_t - eta_{t+1}), with c the log close and eta the mean of the log high and low,
    made within each `by` group on consecutive trading days; negative two-day estimates are set to zero, and the
    monthly spread is the square root of their mean (proportional, e.g. 0.002)."""
    d = df[(df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
    for col in ("contracts", "value"):
        if col in d:
            d = d[d[col] > 0]
    d = d.sort_values(by + ["date"])
    c = np.log(d["close"].astype(float))
    eta = 0.5 * (np.log(d["high"].astype(float)) + np.log(d["low"].astype(float)))
    eta_next = eta.groupby([d[k] for k in by], sort=False).shift(-1)
    s2 = (4.0 * (c - eta) * (c - eta_next)).clip(lower=0.0)
    out = pd.DataFrame({"month": d["date"] + pd.offsets.MonthEnd(0), "symbol": d["symbol"], "s2": s2}).dropna()
    return np.sqrt(out.groupby(["month", "symbol"])["s2"].mean()).rename("spread")


def leg_half_spreads(weights: pd.DataFrame, monthly_spread: pd.Series) -> pd.Series:
    """Median half-spread, per holding month t, of the stocks held in t, measured in month t-1 (when they are
    traded)."""
    sp = monthly_spread.unstack()
    out = {}
    for t, row in weights.iterrows():
        prev = t - pd.offsets.MonthEnd(1)
        names = row.index[row != 0]
        if prev in sp.index and len(names):
            out[t] = 0.5 * float(sp.loc[prev].reindex(names).median())
    return pd.Series(out, dtype=float)
