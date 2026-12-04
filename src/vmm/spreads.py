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


def _cs(h, lo, h_prev, lo_prev, c_prev, clip: bool = True):
    up = (lo - c_prev).clip(lower=0.0).fillna(0.0)    # day t+1 traded entirely above day t's close
    down = (c_prev - h).clip(lower=0.0).fillna(0.0)   # entirely below it
    h2, l2 = h - up + down, lo - up + down
    beta = np.log(h2 / l2) ** 2 + np.log(h_prev / lo_prev) ** 2
    gamma = np.log(np.maximum(h2, h_prev) / np.minimum(l2, lo_prev)) ** 2
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return s.clip(lower=0.0).where(s.notna()) if clip else s


def corwin_schultz(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Two-day spread estimates of one instrument, labelled by the second day (proportional, e.g. 0.002)."""
    h, lo, c = high.astype(float), low.astype(float), close.astype(float)
    return _cs(h, lo, h.shift(1), lo.shift(1), c.shift(1))


def monthly(df: pd.DataFrame, by: list[str], clip_two_day: bool = True) -> pd.Series:
    """Mean two-day spread per (calendar month-end, symbol). Estimates are made within each `by` group (one
    instrument, such as a futures contract) on days with trades (positive high and low, and contracts or traded
    value above zero where given). clip_two_day=False averages the unclipped two-day estimates and sets only a
    negative monthly mean to zero, which removes most of the upward bias that clipping adds when the spread is small
    relative to volatility."""
    d = df[(df["high"] > 0) & (df["low"] > 0)]
    for col in ("contracts", "value"):
        if col in d:
            d = d[d[col] > 0]
    d = d.sort_values(by + ["date"])
    g = d.groupby(by, sort=False)
    s = _cs(d["high"].astype(float), d["low"].astype(float), g["high"].shift(1), g["low"].shift(1),
            g["close"].shift(1), clip=clip_two_day)
    out = pd.DataFrame({"month": d["date"] + pd.offsets.MonthEnd(0), "symbol": d["symbol"], "spread": s}).dropna()
    return out.groupby(["month", "symbol"])["spread"].mean().clip(lower=0.0)


def monthly_abdi_ranaldo(df: pd.DataFrame, by: list[str], clip_two_day: bool = True) -> pd.Series:
    """Abdi and Ranaldo (2017) spread per (calendar month-end, symbol) from close, high and low prices: two-day
    estimates 4 (c_t - eta_t)(c_t - eta_{t+1}), with c the log close and eta the mean of the log high and low,
    made within each `by` group on consecutive trading days; negative two-day estimates are set to zero, and the
    monthly spread is the square root of their mean (proportional, e.g. 0.002). clip_two_day=False averages the
    unclipped two-day estimates and sets only a negative monthly mean to zero."""
    d = df[(df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
    for col in ("contracts", "value"):
        if col in d:
            d = d[d[col] > 0]
    d = d.sort_values(by + ["date"])
    c = np.log(d["close"].astype(float))
    eta = 0.5 * (np.log(d["high"].astype(float)) + np.log(d["low"].astype(float)))
    eta_next = eta.groupby([d[k] for k in by], sort=False).shift(-1)
    s2 = 4.0 * (c - eta) * (c - eta_next)
    if clip_two_day:
        s2 = s2.clip(lower=0.0)
    out = pd.DataFrame({"month": d["date"] + pd.offsets.MonthEnd(0), "symbol": d["symbol"], "s2": s2}).dropna()
    return np.sqrt(out.groupby(["month", "symbol"])["s2"].mean().clip(lower=0.0)).rename("spread")


def simulate_estimators(daily_vol: float, spread: float, months: int = 300, days: int = 21, ticks: int = 100,
                        seed: int = 0) -> dict:
    """Median monthly spread that each estimator reports for simulated prices with a known spread: an efficient log
    price follows a random walk with the given daily volatility, observed through trades at the bid or the ask
    (half the spread either side, chosen at random) `ticks` times a day; the day's high, low and close are taken
    from those trades. Returns the medians of Corwin-Schultz and Abdi-Ranaldo, each with negative two-day estimates
    clipped before averaging and averaged first."""
    rng = np.random.default_rng(seed)
    n = months * days
    steps = rng.normal(0.0, daily_vol / np.sqrt(ticks), (n, ticks)).ravel()
    eff = np.cumsum(steps).reshape(n, ticks)
    side = rng.choice([-1.0, 1.0], size=(n, ticks))
    trade = 100.0 * np.exp(eff) * (1.0 + side * spread / 2.0)
    dates = pd.bdate_range("2020-01-01", periods=days)  # every simulated month uses the same dates
    df = pd.DataFrame({"date": np.tile(dates, months), "symbol": np.repeat(np.arange(months), days),
                       "high": trade.max(axis=1), "low": trade.min(axis=1), "close": trade[:, -1]})
    return {"cs_clipped": float(monthly(df, ["symbol"]).median()),
            "cs_averaged": float(monthly(df, ["symbol"], clip_two_day=False).median()),
            "ar_clipped": float(monthly_abdi_ranaldo(df, ["symbol"]).median()),
            "ar_averaged": float(monthly_abdi_ranaldo(df, ["symbol"], clip_two_day=False).median())}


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


def intraday_abdi_ranaldo(bars: pd.DataFrame, start: str = "15:00", end: str = "15:30") -> float:
    """Abdi and Ranaldo (2017) spread of one stock-day from its one-minute bars between `start` (inclusive) and
    `end` (exclusive): 4 (c_t - eta_t)(c_t - eta_{t+1}) on consecutive bars inside the window, averaged before
    the square root, a negative mean set to zero (proportional full spread, e.g. 0.0004). NaN without two bars."""
    t = bars["date"].dt.strftime("%H:%M")
    b = bars[(t >= start) & (t < end) & (bars["high"] > 0) & (bars["low"] > 0) & (bars["close"] > 0)]
    if len(b) < 2:
        return float("nan")
    c = np.log(b["close"].to_numpy(dtype=float))
    eta = 0.5 * (np.log(b["high"].to_numpy(dtype=float)) + np.log(b["low"].to_numpy(dtype=float)))
    s2 = 4.0 * (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    return float(np.sqrt(max(float(np.mean(s2)), 0.0)))


def intraday_summary(bars: pd.DataFrame) -> dict:
    """One stock-day's one-minute bars: the Abdi-Ranaldo spread in the settlement window 15:00-15:30 and over the
    session from 09:30, and the number of bars and the volume traded in the settlement window."""
    t = bars["date"].dt.strftime("%H:%M")
    close = (t >= "15:00") & (t < "15:30")
    return {"spread_close": intraday_abdi_ranaldo(bars, "15:00", "15:30"),
            "spread_day": intraday_abdi_ranaldo(bars, "09:30", "15:30"),
            "bars_close": int(close.sum()), "volume_close": float(bars.loc[close, "volume"].sum())}
