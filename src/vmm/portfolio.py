"""From weights to gross and net monthly excess returns: financing, traded value, costs, break-even cost.

`base_turnover` is the one-way monthly turnover of a leg (the fraction of its holdings replaced), so a leg of size
|w| trades 2 * base_turnover * |w| (sales plus purchases). Long-short tiers (tier1, tier2) hold w long and w short,
so both legs trade, and a change of scale trades both legs (2 * |w_t - w_{t-1}|). Long-only tiers trade one leg;
the hedged long-only tier also trades index futures |beta_t w_t - beta_{t-1} w_{t-1}|. No trade is charged for
entering the first month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

LONG_SHORT = {"tier1", "tier2", "F"}
FUTURES_HELD = {"tier2", "F"}  # tiers whose legs are held through single-stock futures
HEDGED = {"tier3_hedged", "FH"}  # long-only tiers with an index-futures hedge


def _stock_trades(w: pd.Series, holdings: dict, futures: bool) -> tuple[pd.Series, pd.Series]:
    """Outright trades and futures rolls from stock-level holdings: the book bought at the end of t-1 (weights a_t
    per unit of exposure, scaled by w_t) replaces the book held during t-1 after it drifted, w_{t-1} a_{t-1}
    (1 + R_{t-1}); nothing is charged for entering the first month. Futures books are traded in the near-month
    contract and rolled into the next contract once a month, the day before expiry (2 x the gross book)."""
    a = holdings["weights"].reindex(w.index).fillna(0.0)
    R = holdings["returns"].reindex(index=w.index, columns=a.columns).fillna(0.0)
    cur = a.mul(w, axis=0)
    prev = (a.shift(1) * (1.0 + R.shift(1))).mul(w.shift(1), axis=0)
    first = w.shift(1).isna()
    if futures:
        roll = 2.0 * cur.abs().sum(axis=1)
    else:
        roll = pd.Series(0.0, index=w.index)
    main = (cur - prev).abs().sum(axis=1).where(~first, 0.0)
    return main, roll


def managed_gross(base_m: pd.Series, w: pd.Series, spread_ann: float = 0.01) -> pd.Series:
    """w * base excess return minus the financing spread on exposure above 1."""
    w = w.reindex(base_m.index)
    return w * base_m - np.maximum(w - 1.0, 0.0) * spread_ann / 12.0


def traded_value(w: pd.Series, tier: str, base_turnover: float, hedge_beta: pd.Series | None = None,
                 leg_returns: pd.DataFrame | None = None, leg_weights: dict | None = None,
                 holdings: dict | None = None) -> pd.DataFrame:
    """Value traded each month per unit of capital: 'main' (stocks), 'hedge' (index futures), 'roll' (futures
    rolled at expiry).

    With stock-level `holdings` (weights and monthly returns of each stock) the trades are measured exactly (see
    `_stock_trades`). Otherwise, with `leg_returns` (monthly returns of each portfolio) and `leg_weights` (each
    portfolio's share of the exposure), a portfolio that drifted during month t-1 is reset to its target at the end
    of t-1, a_j * |w_t - w_{t-1} (1 + R_j,t-1)|, on top of the assumed `base_turnover`. Without either, only
    changes of scale are traded."""
    w = w.astype(float)
    legs = 2.0 if tier in LONG_SHORT else 1.0
    roll = pd.Series(0.0, index=w.index)
    if holdings is not None:
        main, roll = _stock_trades(w, holdings, tier in FUTURES_HELD)
    elif leg_returns is not None and leg_weights:
        R = leg_returns.reindex(w.index)
        prev = w.shift(1)
        reset = sum(a * (w - prev * (1.0 + R[j].shift(1))).abs() for j, a in leg_weights.items()).fillna(0.0)
        main = sum(leg_weights.values()) * 2.0 * base_turnover * w.abs() + reset
    else:
        main = legs * (2.0 * base_turnover * w.abs() + w.diff().abs().fillna(0.0))
    if tier in FUTURES_HELD and holdings is None:
        roll = 2.0 * legs * w.abs()  # each futures leg is closed and reopened at the monthly roll
    if tier in HEDGED and hedge_beta is not None:
        exposure = hedge_beta.reindex(w.index) * w
        hedge = exposure.diff().abs().fillna(0.0)
        roll = 2.0 * exposure.abs()  # the index-futures hedge rolls as well
    else:
        hedge = pd.Series(0.0, index=w.index)
    return pd.DataFrame({"main": main, "hedge": hedge, "roll": roll})


def managed_net(gross: pd.Series, traded: pd.DataFrame, cost: float | pd.Series, hedge_cost: float = 0.0002,
                roll_cost: float | pd.Series = 0.0) -> pd.Series:
    """Gross return minus one-way costs times traded value (costs may vary by month); futures rolls are charged
    at `roll_cost`."""
    t = traded.reindex(gross.index)
    roll = t["roll"] if "roll" in t else 0.0
    return gross - cost * t["main"] - hedge_cost * t["hedge"] - roll_cost * roll


def _sharpe(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std())


def breakeven_cost(gross_managed: pd.Series, gross_unmanaged: pd.Series, traded_managed: pd.Series,
                   traded_unmanaged: pd.Series, hi: float = 0.05) -> float:
    """One-way cost at which managed and unmanaged Sharpe ratios are equal.

    Returns 0.0 if the managed strategy is worse even without costs and inf if it is still better at `hi`.
    """
    idx = gross_managed.dropna().index.intersection(gross_unmanaged.dropna().index)
    gm, gu = gross_managed.loc[idx], gross_unmanaged.loc[idx]
    tm, tu = traded_managed.reindex(idx), traded_unmanaged.reindex(idx)
    f = lambda c: _sharpe(gm - c * tm) - _sharpe(gu - c * tu)  # noqa: E731
    lo_v, hi_v = f(0.0), f(hi)
    if lo_v <= 0:
        return 0.0
    if hi_v > 0:
        return float(np.inf)
    return float(brentq(f, 0.0, hi, xtol=1e-10))


def breakeven_zero_sharpe(gross: pd.Series, traded: pd.Series) -> float:
    """One-way cost at which the strategy's mean net return, and so its Sharpe ratio, reaches zero."""
    idx = gross.dropna().index
    g, tv = float(gross.loc[idx].mean()), float(traded.reindex(idx).fillna(0.0).mean())
    if g <= 0:
        return 0.0
    return float(np.inf) if tv <= 0 else g / tv


def cost_multiplier_zero(gross: pd.Series, net: pd.Series) -> float:
    """Factor k by which every cost the strategy pays (outright trades, rolls, hedge: gross minus net) can be
    multiplied before its mean net return, and so its Sharpe ratio, reaches zero."""
    D = pd.concat([gross.rename("g"), net.rename("n")], axis=1).dropna()
    g, c = float(D["g"].mean()), float((D["g"] - D["n"]).mean())
    if g <= 0:
        return 0.0
    return float(np.inf) if c <= 0 else g / c


def cost_multiplier_breakeven(gross_m: pd.Series, net_m: pd.Series, gross_u: pd.Series, net_u: pd.Series,
                              hi: float = 50.0) -> float:
    """Factor k on every cost each strategy pays at which the managed and unmanaged net Sharpe ratios are equal;
    0 if the managed strategy is worse even without costs, inf if it is still better at `hi`."""
    D = pd.concat([gross_m.rename("gm"), net_m.rename("nm"), gross_u.rename("gu"), net_u.rename("nu")],
                  axis=1).dropna()
    cm, cu = D["gm"] - D["nm"], D["gu"] - D["nu"]
    f = lambda k: _sharpe(D["gm"] - k * cm) - _sharpe(D["gu"] - k * cu)  # noqa: E731
    if f(0.0) <= 0:
        return 0.0
    if f(hi) > 0:
        return float(np.inf)
    return float(brentq(f, 0.0, hi, xtol=1e-10))

