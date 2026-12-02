"""Anatomy of momentum crashes: crash months, drawdown episodes, winner and loser legs, and the Daniel-Moskowitz
option-like market exposure of momentum in bear-market rebounds."""
from __future__ import annotations

import numpy as np
import pandas as pd


def crash_months(wml_m: pd.Series, q: float = 0.01) -> pd.DatetimeIndex:
    """Months whose return is at or below the q-quantile."""
    x = wml_m.dropna()
    return x.index[x <= x.quantile(q)]


def drawdown_episodes(wml_m: pd.Series, threshold: float = -0.20) -> pd.DataFrame:
    """Episodes in which wealth falls more than |threshold| below its running peak.

    start: month of the peak; trough: month of the lowest wealth; end: first month wealth regains the peak
    (NaT if never); depth: trough wealth / peak wealth - 1.
    """
    x = wml_m.dropna()
    w = (1.0 + x).cumprod()
    eps, peak_v, peak_t, i = [], 1.0, x.index[0], 0
    while i < len(w):
        v = w.iloc[i]
        if v >= peak_v:
            peak_v, peak_t = v, w.index[i]
            i += 1
            continue
        j = i
        while j < len(w) and w.iloc[j] < peak_v:
            j += 1
        seg = w.iloc[i:j]
        depth = seg.min() / peak_v - 1.0
        if depth <= threshold:
            eps.append({"start": peak_t, "trough": seg.idxmin(), "end": w.index[j] if j < len(w) else pd.NaT,
                        "depth": float(depth)})
        i = j
    return pd.DataFrame(eps, columns=["start", "trough", "end", "depth"])


def leg_decomposition(legs_m: pd.DataFrame) -> pd.DataFrame:
    """WML = winners + losers, with winners = 0.5 (WS + WB) and losers = -0.5 (LS + LB)."""
    return pd.DataFrame({"winners": 0.5 * (legs_m.WS + legs_m.WB), "losers": -0.5 * (legs_m.LS + legs_m.LB)})


def option_regression(port_m: pd.Series, mkt_m: pd.Series, bear: pd.Series, lags: int = 6) -> dict:
    """Daniel and Moskowitz (2016): r = a0 + aB I_B + [b0 + I_B (bB + I_U bBU)] R_m + e, with I_U = 1{R_m > 0}."""
    import statsmodels.api as sm

    D = pd.concat([port_m.rename("y"), mkt_m.rename("m"), bear.rename("B")], axis=1).dropna()
    up = (D.m > 0).astype(float)
    X = pd.DataFrame({"a0": 1.0, "a_B": D.B, "b0": D.m, "b_B": D.B * D.m, "b_BU": D.B * up * D.m}, index=D.index)
    res = sm.OLS(D.y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = {k: float(v) for k, v in res.params.items()}
    out.update({f"t_{k}": float(v) for k, v in res.tvalues.items()})
    out["n"] = int(len(D))
    return out


def episode_table(strats: pd.DataFrame, episodes: pd.DataFrame, phase: str = "loss") -> pd.DataFrame:
    """Cumulative return of each strategy over each episode's loss phase (after the peak to the trough) or
    recovery phase (after the trough to the end). A strategy without a return in every month of the window is
    missing (NaN) for that episode."""
    rows = []
    for _, e in episodes.iterrows():
        a, b = (e.start, e.trough) if phase == "loss" else (e.trough, e.end)
        if pd.isna(b):
            b = strats.index[-1]
        seg = strats.loc[(strats.index > a) & (strats.index <= b)]
        rows.append(((1.0 + seg).prod() - 1.0).where(seg.notna().all()))
    return pd.DataFrame(rows).reset_index(drop=True)
