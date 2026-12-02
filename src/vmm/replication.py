"""The published recipes in their original form, gross of costs, for comparison with the international evidence.

bsc_uncapped: Barroso and Santa-Clara (2015), 126-day realised variance, 12% target, no leverage cap.
mm_full: Moreira and Muir (2017), constant set on the whole sample (not implementable in real time).
dm_full: Daniel and Moskowitz (2016), regressions and scale on the whole sample, 19% target, no cap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vmm import recipes as R
from vmm.evaluate.perf import perf_table
from vmm.forecasters.simple import rolling_rv
from vmm.pipeline import monthly_base


def replication_weights(r_daily: pd.Series, market_total_daily: pd.Series) -> pd.DataFrame:
    base_m = monthly_base(r_daily)
    W = {
        "unmanaged": pd.Series(1.0, index=base_m.index),
        "bsc_uncapped": R.bsc_weights(rolling_rv(126)(r_daily), target_ann=0.12, cap=None),
        "mm_full": R.mm_weights(r_daily, base_m, realtime=False, cap=None),
        "dm_full": R.dm_weights(r_daily, base_m, market_total_daily, realtime=False, target_ann=0.19, cap=None),
    }
    return pd.DataFrame(W).reindex(base_m.index)


def replication_table(r_daily: pd.Series, market_total_daily: pd.Series, periods: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """One row per (strategy, period): gross performance, weight range and mean monthly change in scale."""
    base_m = monthly_base(r_daily)
    W = replication_weights(r_daily, market_total_daily)
    rows = []
    for s in W.columns:
        for label, (a, b) in periods.items():
            w = W[s].loc[a:b].dropna()
            x = (w * base_m.reindex(w.index)).dropna()
            if len(x) < 24:
                continue
            p = perf_table(x)
            p.update({"strategy": s, "period": label, "w_min": float(w.min()), "w_max": float(w.max()),
                      "w_mean": float(w.mean()), "scale_turnover": float(w.diff().abs().mean() if len(w) > 1 else 0.0),
                      "first_month": str(x.index[0].date())})
            rows.append(p)
    tab = pd.DataFrame(rows).set_index(["strategy", "period"])
    tab["scale_turnover"] = tab["scale_turnover"].fillna(0.0)
    return tab
