"""Which one-minute futures bars to request from ICICI Direct's Breeze API for the intraday cost check: the
near-month contract of a seeded random sample of the stocks in the book formed on each month-end (long or short), and the near
and next contracts of a sample of held stocks on each roll day (the last trading day before the near contract
expires). One request returns one stock-day of one contract."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def to_bars(rows: pd.DataFrame) -> pd.DataFrame:
    """One Breeze response (one stock-day of one contract) as one-minute bars: columns date (the minute the bar
    starts, exchange time), open, high, low, close, volume; minutes with trades only, in time order."""
    if rows.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    b = rows.assign(date=pd.to_datetime(rows["datetime"]))[BAR_COLUMNS]
    b = b[b["volume"] > 0].sort_values("date").drop_duplicates("date", keep="last")
    return b.reset_index(drop=True)


def response_rows(res) -> pd.DataFrame | None:
    """The rows of one Breeze historical-data response, or None when the call failed (an error, or no "Success"
    list), so that a failed call is not saved as a day without trades and is requested again later."""
    if not isinstance(res, dict) or not isinstance(res.get("Success"), list):
        return None
    return pd.DataFrame(res["Success"])


def needs_retry(path) -> bool:
    """A saved response that is empty and has not been requested a second time. Older runs saved failed calls as
    empty responses, so each empty response is requested once more; the second answer is final (column retried)."""
    path = Path(path)
    if not path.exists():
        return False
    d = pd.read_parquet(path)
    return d.drop(columns=["symbol", "kind"], errors="ignore").empty and "retried" not in d.columns


def _sample(names: list[str], k: int, rng: np.random.Generator) -> list[str]:
    names = sorted(names)
    return names if len(names) <= k else sorted(rng.choice(names, size=k, replace=False).tolist())


def month_end_requests(weights: pd.DataFrame, futures: pd.DataFrame, per_day: int = 25, seed: int = 0,
                       start: str = "2011-01", end: str = "2025-12") -> pd.DataFrame:
    """For each month-end trading day d in start..end: up to `per_day` stocks of the book held in the next month
    (bought or reweighted on d), each with its near contract on d (the first expiry after d)."""
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex(futures["date"].unique()).sort_values()
    days = days[(days >= start) & (days <= pd.Period(end).end_time)]
    rows = []
    for d in pd.Series(days).groupby(days.to_period("M")).max():
        nxt = d + pd.offsets.MonthEnd(1)
        if nxt not in weights.index:
            continue
        book = weights.columns[weights.loc[nxt] != 0].tolist()
        on_d = futures[futures["date"] == d]
        near = on_d[on_d["expiry"] > d].groupby("symbol")["expiry"].min()
        for s in _sample([s for s in book if s in near.index], per_day, rng):
            rows.append({"date": d, "symbol": s, "expiry": near[s], "kind": "month_end"})
    return pd.DataFrame(rows, columns=["date", "symbol", "expiry", "kind"])


def roll_requests(weights: pd.DataFrame, futures: pd.DataFrame, per_day: int = 10, seed: int = 1,
                  start: str = "2011-01", end: str = "2025-12") -> pd.DataFrame:
    """For each month in start..end: the last trading day before the month's first expiry, and for up to
    `per_day` stocks held that month, the expiring (near) and the following (next) contract."""
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex(futures["date"].unique()).sort_values()
    rows = []
    for m in pd.period_range(start, end, freq="M"):
        me = m.to_timestamp(how="end").normalize()
        if me not in weights.index:
            continue
        in_m = futures[(futures["expiry"] >= m.start_time) & (futures["expiry"] <= m.end_time)]
        if in_m.empty:
            continue
        expiry = in_m["expiry"].min()
        before = days[days < expiry]
        if len(before) == 0:
            continue
        rday = before[-1]
        on_r = futures[futures["date"] == rday]
        held = weights.columns[weights.loc[me] != 0].tolist()
        for s in _sample([s for s in held if s in set(on_r["symbol"])], per_day, rng):
            ex = sorted(on_r.loc[(on_r["symbol"] == s) & (on_r["expiry"] >= expiry), "expiry"].unique())[:2]
            for e, kind in zip(ex, ("roll_near", "roll_next")):
                rows.append({"date": rday, "symbol": s, "expiry": e, "kind": kind})
    return pd.DataFrame(rows, columns=["date", "symbol", "expiry", "kind"])
