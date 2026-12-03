"""Helpers for robustness checks and for volatility management of an investable momentum index."""
from __future__ import annotations

import numpy as np
import pandas as pd

from vmm import portfolio as P
from vmm import recipes as R
from vmm.evaluate import perf as PF
from vmm.evaluate import tests as T
from vmm.forecasters.simple import rolling_rv


def drift_report(new: pd.Series, old: pd.Series) -> dict:
    """Agreement of a factor's daily returns across two releases of the library, on their common days."""
    a, b = new.align(old, join="inner")
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    ma = (1 + a).groupby(a.index.to_period("M")).prod() - 1
    mb = (1 + b).groupby(b.index.to_period("M")).prod() - 1
    d = a - b
    return {"corr_daily": float(a.corr(b)), "corr_monthly": float(ma.corr(mb)),
            "mean_diff_ann": float(d.mean() * 252), "te_ann": float(d.std() * np.sqrt(252)),
            "n_days": int(len(a)), "start": str(a.index[0].date()), "end": str(a.index[-1].date())}


def quarterly_hold(w: pd.Series) -> pd.Series:
    """Weights reset only in January, April, July and October and held for three months."""
    return w.where(w.index.month.isin([1, 4, 7, 10])).ffill()


def headline_metrics(ret: pd.DataFrame, strategies: list[str], window: tuple[str, str], reps: int = 10000,
                     kind: str = "net") -> pd.DataFrame:
    """Sharpe ratio, certainty-equivalent gain and drawdown against the unmanaged factor over a window."""
    win = ret.loc[window[0]:window[1]]
    u = win[f"unmanaged|{kind}"].dropna()
    rows = {}
    for s in strategies:
        x = win[f"{s}|{kind}"].dropna()
        x = x.loc[x.index.intersection(u.index)]
        uu = u.reindex(x.index)  # the unmanaged series on the same months as the strategy
        px, pu = PF.perf_table(x), PF.perf_table(uu)
        rows[s] = {"sharpe": px["sharpe"], "sharpe_unmanaged": pu["sharpe"], "ce_gain": px["ce_ann"] - pu["ce_ann"],
                   "mdd": px["mdd"], "mdd_unmanaged": pu["mdd"], "p_boot": T.sharpe_diff_boot(x, uu, reps=reps),
                   "n": int(len(x))}
    return pd.DataFrame.from_dict(rows, orient="index")


def index_vol_managed(ex_daily: pd.Series, target_ann: float = 0.12, cap: float = 2.0,
                      one_way_cost: float = 0.001, spread_ann: float = 0.01) -> pd.DataFrame:
    """Barroso-Santa-Clara scaling of an investable index (daily excess returns): the index is held through a fund,
    so only changes of scale are traded."""
    from vmm.pipeline import monthly_base

    base = monthly_base(ex_daily)
    w = R.bsc_weights(rolling_rv(126)(ex_daily), target_ann, cap).reindex(base.index)
    w = w.where(base.notna())
    g = P.managed_gross(base, w.dropna(), spread_ann)
    tv = P.traded_value(w.dropna(), "tier3_long", base_turnover=0.0)
    net = P.managed_net(g, tv, one_way_cost, 0.0)
    return pd.DataFrame({"index|gross": base, "index|net": base, "managed|gross": g, "managed|net": net,
                         "managed|w": w}).reindex(base.index)


def minimum_capital(counts: pd.DataFrame, w: pd.Series, floors: dict) -> pd.Series:
    """Smallest capital at which every stock of an equally weighted long-short futures book is at least one
    contract: each stock's position is w / n of capital, so capital must be at least floor * n / w for the leg
    with more stocks, where `floors` maps the date from which each minimum contract value (rupees) applies."""
    fl = pd.Series(floors, dtype=float)
    fl.index = pd.to_datetime(fl.index)
    floor_t = fl.sort_index().reindex(counts.index.union(fl.index)).ffill().reindex(counts.index)
    n = counts[["winners", "losers"]].max(axis=1)
    return (floor_t * n / w.reindex(counts.index)).where(w.reindex(counts.index) > 0)
