"""Market series: NSE index total-return levels (niftyindices.com) and India VIX (NSE)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

_VALUE_NAMES = ("Total Returns Index", "TotalReturnsIndex", "TRI", "Close")


def _dates(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(values).astype(str).str.strip(), format="mixed", dayfirst=True))


def _series(dates, values) -> pd.Series:
    s = pd.Series(pd.to_numeric(pd.Series(values).astype(str).str.replace(",", "").str.strip()).to_numpy(),
                  index=_dates(dates)).sort_index()
    return s[~s.index.duplicated(keep="last")].dropna()


def index_tri_from_rows(rows: list[dict]) -> pd.Series:
    """Total-return index levels from niftyindices.com API rows ({'Date': ..., 'TotalReturnsIndex': ...})."""
    df = pd.DataFrame(rows)
    df.columns = [c.strip() for c in df.columns]
    col = next(c for c in _VALUE_NAMES if c in df.columns)
    return _series(df["Date"], df[col])


TRI_URL = "https://www.niftyindices.com/BackPage/getTotalReturnIndexString"
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def tri_year_windows(start_year: int, end_year: int) -> list[tuple[str, str]]:
    """Calendar-year request windows; the niftyindices.com service returns at most one year per request."""
    return [(f"01-Jan-{y}", f"31-Dec-{y}") for y in range(start_year, end_year + 1)]


def _niftyindices_post():
    import json

    import requests

    s = requests.Session()
    s.get("https://www.niftyindices.com/reports/historical-data", headers={"User-Agent": _UA}, timeout=60)
    h = {"User-Agent": _UA, "Content-Type": "application/json; charset=utf-8", "X-Requested-With": "XMLHttpRequest",
         "Accept": "application/json, text/javascript, */*; q=0.01", "Origin": "https://www.niftyindices.com",
         "Referer": "https://www.niftyindices.com/reports/historical-data"}

    def post(cinfo: str) -> list[dict]:
        r = s.post(TRI_URL, data=json.dumps({"cinfo": cinfo}), headers=h, timeout=60)
        r.raise_for_status()
        return json.loads(r.text) if r.text.strip().startswith("[") else []
    return post


def fetch_tri(name: str, start_year: int, end_year: int, post=None) -> pd.Series:
    """Daily total-return index of an NSE index from niftyindices.com, requested one calendar year at a time."""
    post = post or _niftyindices_post()
    rows = []
    for a, b in tri_year_windows(start_year, end_year):
        rows += post("{'name':'%s','startDate':'%s','endDate':'%s','indexName':'%s'}" % (name, a, b, name))
    return index_tri_from_rows(rows)


def load_index_tri(path: Path) -> pd.Series:
    """Daily total-return index level from a CSV with a Date column and a TRI/close column."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    col = next((c for c in _VALUE_NAMES if c in df.columns), None)
    if col is None:
        raise ValueError(f"no index level column in {path}: {list(df.columns)}")
    return _series(df["Date"], df[col])


def index_returns(level: pd.Series) -> pd.Series:
    """Simple daily returns of an index level series."""
    return level.pct_change().dropna()


def load_india_vix(path: Path) -> pd.Series:
    """Daily India VIX close (annualised per cent); NSE historical CSV with padded headers."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    v = _series(df["Date"], df["Close"])
    if (v <= 0).any():
        raise ValueError(f"non-positive India VIX values in {path}")
    return v
