"""Daily excess-return series for the three tradability tiers.

tier1        WML, the IIMA momentum factor (long-short, all sizes)
tier2        WB - LB, large-cap winners minus large-cap losers
tier3_long   WB - RF, large-cap winners, long only
tier3_hedged (WB - RF) - beta * market excess return, beta estimated in real time
"""
from __future__ import annotations

import pandas as pd

from vmm.data.market import index_returns


def _last_trading_day_values(s: pd.Series) -> pd.Series:
    """Value on the last trading day of each month, indexed by calendar month-end."""
    return s.groupby(s.index.to_period("M")).last().pipe(lambda x: x.set_axis(x.index.to_timestamp("M")))


def rolling_beta(y: pd.Series, x: pd.Series, window: int = 252) -> pd.Series:
    """Beta of y on x over the `window` trading days ending at month-end t-1, labelled by month t's month-end."""
    y, x = y.align(x, join="inner")
    minp = int(0.8 * window)
    beta_d = y.rolling(window, min_periods=minp).cov(x) / x.rolling(window, min_periods=minp).var()
    at_me = _last_trading_day_values(beta_d.dropna())
    held = at_me.shift(1, freq="ME")  # estimated at end of month t-1, used during month t
    return held.dropna()


def tier_daily(factors: pd.DataFrame, legs: pd.DataFrame, market_tr: pd.Series | None = None,
               mf_is_excess: bool = True, beta_window: int = 252,
               market_excess: pd.Series | None = None) -> pd.DataFrame:
    """Daily excess returns of the four tier series on the factor-file calendar (NaN where a leg is missing).

    The hedge market is `market_excess` if given, else the total-return level `market_tr` minus RF, else MF."""
    idx = factors.index
    lg = legs.reindex(idx)
    rf = factors.RF
    if market_excess is not None:
        mkt_ex = market_excess.reindex(idx)
    elif market_tr is None:
        mkt_ex = factors.MF if mf_is_excess else factors.MF - rf
    else:
        mkt_ex = index_returns(market_tr).reindex(idx) - rf
    wb_ex = lg.WB - rf
    beta_m = rolling_beta(wb_ex, mkt_ex, beta_window)
    month_end = idx.to_period("M").to_timestamp("M")
    beta_d = pd.Series(beta_m.reindex(month_end).to_numpy(), index=idx)
    return pd.DataFrame({
        "tier1": factors.WML,
        "tier2": lg.WB - lg.LB,
        "tier3_long": wb_ex,
        "tier3_hedged": wb_ex - beta_d * mkt_ex,
    }, index=idx)


def _compound(daily: pd.Series) -> pd.Series:
    """Compounded monthly return labelled by calendar month-end; missing if any day of the month is missing."""
    per = daily.index.to_period("M")
    missing = daily.isna().groupby(per).any()
    m = (1.0 + daily.fillna(0.0)).groupby(per).prod() - 1.0
    m[missing.to_numpy()] = float("nan")
    m.index = m.index.to_timestamp(how="end").normalize()
    return m


def tier_monthly(factors: pd.DataFrame, legs: pd.DataFrame, market_excess: pd.Series | None = None,
                 beta: pd.Series | None = None, beta_window: int = 252) -> pd.DataFrame:
    """Monthly excess returns of the tiers held for the month (buy and hold): each portfolio is compounded within
    the month and the long-short return is winners minus losers. The IIMA factor instead compounds the daily
    long-short difference, which re-balances the two sides every day.

    Tier 1 falls back to the compounded daily factor in a month where a portfolio file has a missing day; the hedge
    holds beta (estimated to the end of the previous month) times the index futures excess return."""
    idx = factors.index
    lg = legs.reindex(idx)
    rf = factors.RF
    mkt_ex = factors.MF if market_excess is None else market_excess.reindex(idx)
    L = {c: _compound(lg[c]) for c in ("WB", "WS", "LB", "LS")}
    rf_m = _compound(rf)
    t1 = 0.5 * ((L["WS"] - L["LS"]) + (L["WB"] - L["LB"]))
    t1 = t1.where(t1.notna(), _compound(factors.WML))
    long_ex = L["WB"] - rf_m
    fut_ex = _compound(mkt_ex + rf) - rf_m  # index futures earn the index return over cash
    if beta is None:
        beta = rolling_beta(lg.WB - rf, mkt_ex, beta_window)
    hedged = long_ex - beta.reindex(long_ex.index) * fut_ex
    return pd.DataFrame({"tier1": t1, "tier2": L["WB"] - L["LB"], "tier3_long": long_ex, "tier3_hedged": hedged})
