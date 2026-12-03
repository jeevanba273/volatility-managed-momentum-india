"""Checks of the adjusted NSE stock returns against an independent price source."""
from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_returns_from_close(close: pd.DataFrame) -> pd.DataFrame:
    """Monthly returns (labelled by calendar month-end) from the last close of one month to the last close of the
    next, one column per stock. A month without a close has no return, and neither has the month after it."""
    last = close.groupby(close.index.to_period("M")).last()
    last = last.reindex(pd.period_range(last.index.min(), last.index.max(), freq="M"))
    r = last / last.shift(1) - 1.0
    r.index = r.index.to_timestamp(how="end").normalize()
    return r


def held_without_last_price(weights: pd.DataFrame, fut: pd.DataFrame) -> pd.DataFrame:
    """Held stock-months (non-zero weight, months labelled by month-end) whose futures have no valid settlement
    price on the month's last futures trading day: contracts that stopped trading early (mergers, suspensions),
    which the tier holds at their last price."""
    f = fut[fut["settle"] > 0]
    month = f["date"] + pd.offsets.MonthEnd(0)
    last_day = f["date"].groupby(month).transform("max")
    alive = set(zip(month[f["date"] == last_day], f.loc[f["date"] == last_day, "symbol"]))
    held = weights.stack()
    held = held[held != 0]
    rows = [(m, s, float(w)) for (m, s), w in held.items() if (m, s) not in alive]
    return pd.DataFrame(rows, columns=["month", "symbol", "weight"])


def portfolio_effect(weights: pd.DataFrame, delta: pd.DataFrame) -> pd.Series:
    """Change in a portfolio's monthly return when its stocks' returns change by `delta` (missing changes are
    zero): the sum over stocks of weight times change."""
    d = delta.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    return (weights * d).sum(axis=1)


def compare(ours: pd.DataFrame, theirs: pd.DataFrame, mask: pd.DataFrame | None = None,
            big: float = 0.05) -> dict:
    """Agreement of two monthly return panels on the cells where `mask` is True and ours has a return: how many cells
    the external source covers, the share of cells within 1% and 5% of each other, their correlation, and the cells
    that differ by more than `big`."""
    ours = ours.copy()
    if mask is not None:
        ours = ours.where(mask.reindex(index=ours.index, columns=ours.columns).fillna(False).astype(bool))
    a = ours.stack().rename("ours")
    b = theirs.reindex(index=ours.index, columns=ours.columns).stack().rename("theirs")
    both = pd.concat([a, b], axis=1).dropna()
    d = both["ours"] - both["theirs"]
    mm = both.assign(diff=d)[d.abs() > big].reset_index()
    mm.columns = ["month", "symbol", "ours", "theirs", "diff"]
    mm = mm.reindex(mm["diff"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    n = int(len(both))
    return {"n": n, "n_masked": int(len(a)), "coverage": float(n / len(a)) if len(a) else np.nan,
            "symbols": int(both.index.get_level_values(1).nunique()),
            "share_within_1pct": float((d.abs() <= 0.01).mean()) if n else np.nan,
            "share_within_5pct": float((d.abs() <= big).mean()) if n else np.nan,
            "corr": float(both["ours"].corr(both["theirs"])) if n > 2 else np.nan,
            "median_abs_diff": float(d.abs().median()) if n else np.nan,
            "mismatches": mm}


def crash_audit(weights: pd.DataFrame, fut_returns: pd.DataFrame, ours: pd.DataFrame, theirs: pd.DataFrame,
                events: dict, months, top: int = 5) -> pd.DataFrame:
    """For each crash month, the `top` stocks whose futures positions lost the most (weight times the month's
    futures return), with the leg, the stock's adjusted cash return from the exchange files and from the
    independent source, the difference, and the price adjustment applied that month if any."""
    rows = []
    for m in months:
        w, r = weights.loc[m], fut_returns.loc[m].reindex(weights.columns)
        c = (w * r)[w != 0].dropna()
        for s in c.sort_values().index[:top]:
            o, t = ours.at[m, s] if s in ours else np.nan, theirs.at[m, s] if s in theirs else np.nan
            rows.append({"month": m, "symbol": s, "leg": "winners" if w[s] > 0 else "losers", "weight": float(w[s]),
                         "futures_return": float(r[s]), "cash_return": float(o), "yahoo_return": float(t),
                         "yahoo_minus_ours": float(t - o), "adjustment": events.get((m, s), ""),
                         "contribution": float(c[s]), "book_return": float(c.sum())})
    return pd.DataFrame(rows)
