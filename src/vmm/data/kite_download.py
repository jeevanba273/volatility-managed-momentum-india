"""Read-only download of one-minute bars from Kite Connect (Zerodha): the live stock-futures contracts and their
cash stocks, and the cash history of chosen stocks. Only the instruments and historical-data endpoints are called.
Credentials come from the environment (KITE_API_KEY and today's KITE_ACCESS_TOKEN); nothing is printed or saved
except the bars."""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import pandas as pd

INDEX_FUTURES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}


def date_chunks(start: dt.date, end: dt.date, days: int = 55) -> list[tuple[dt.date, dt.date]]:
    """Consecutive, non-overlapping date ranges covering start..end, each shorter than `days` (Kite serves at
    most 60 days of minute bars per request)."""
    out, a = [], start
    while a <= end:
        b = min(a + dt.timedelta(days=days - 1), end)
        out.append((a, b))
        a = b + dt.timedelta(days=1)
    return out


def stock_futures(instruments: list[dict]) -> list[dict]:
    """The single-stock futures among Kite's NFO instruments (index futures left out)."""
    return [i for i in instruments if i.get("segment") == "NFO-FUT" and i.get("instrument_type") == "FUT"
            and i.get("name") not in INDEX_FUTURES]


def minute_bars(kite, token: int, start: dt.date, end: dt.date, pause: float = 0.35, tries: int = 4) -> pd.DataFrame:
    """One-minute bars (date, open, high, low, close, volume, and oi for derivatives) for one instrument."""
    frames = []
    for a, b in date_chunks(start, end):
        for k in range(tries):
            try:
                rows = kite.historical_data(token, dt.datetime.combine(a, dt.time(9, 0)),
                                            dt.datetime.combine(b, dt.time(16, 0)), "minute", oi=True)
                break
            except Exception:  # network errors and rate limits: wait and retry
                if k == tries - 1:
                    raise
                time.sleep(2.0 * (k + 1))
        time.sleep(pause)
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("date").sort_values("date")


def save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
