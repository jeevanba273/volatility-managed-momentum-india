"""Turnover of momentum legs, used to calibrate the base-portfolio trading in the cost model.

Legs are formed at each month-end F on the return from F-12 to F-1 months (skipping the latest month), equal-
weighted top and bottom `top` fractions. Turnover is one-way: half the sum of absolute weight changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_signal(prices: pd.DataFrame, skip: int = 1, lookback: int = 12) -> pd.DataFrame:
    """Return from month-end F-lookback to F-skip, for each formation month-end F."""
    return prices.shift(skip) / prices.shift(lookback) - 1.0


def momentum_legs(prices: pd.DataFrame, top: float = 0.3, skip: int = 1, lookback: int = 12) -> dict[str, pd.DataFrame]:
    """Equal-weight winner and loser holdings at each month-end (stocks need a price at F and a full signal)."""
    sig = momentum_signal(prices, skip, lookback).where(prices.notna())
    winners = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    losers = winners.copy()
    for F in prices.index:
        s = sig.loc[F].dropna()
        k = int(round(top * len(s)))
        if k < 1:
            continue
        ranked = s.sort_values()
        losers.loc[F, ranked.index[:k]] = 1.0 / k
        winners.loc[F, ranked.index[-k:]] = 1.0 / k
    return {"winners": winners, "losers": losers}


def leg_turnover(holdings: pd.DataFrame) -> pd.Series:
    """One-way turnover per month: 0.5 * sum |h_t - h_{t-1}| (first month dropped)."""
    return (0.5 * holdings.diff().abs().sum(axis=1)).iloc[1:]


def summarise(legs: dict[str, pd.DataFrame], start: str) -> dict:
    out = {}
    for name, h in legs.items():
        active = h[h.sum(axis=1) > 0]
        t = leg_turnover(active).loc[start:]
        out[name] = {"mean": float(t.mean()), "median": float(t.median()), "months": int(len(t))}
    out["mean_of_legs"] = float(np.mean([v["mean"] for v in out.values()]))
    return out
