"""NSE symbol changes: map the symbol a stock traded under on a date to the symbol it trades under today.

Each day's bhavcopy carries the symbol in force that day (Infosys was INFOSYSTCH until 29 June 2011), while NSE's
corporate-action records carry today's symbol. Mapping every row to today's symbol also keeps a renamed stock's
price history in one piece. A symbol given up in a change can later be taken by another company, so the mapping
depends on the date.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_changes(path: Path) -> pd.DataFrame:
    """NSE's symbol-change file as old, new, date (the first trading day under the new symbol)."""
    d = pd.read_csv(path, dtype=str)
    d.columns = [c.strip().upper() for c in d.columns]
    out = pd.DataFrame({"old": d["OLD SYMBOL"].str.strip(), "new": d["NEW SYMBOL"].str.strip(),
                        "date": pd.to_datetime(d["EFFECTIVE DATE"].str.strip(), format="%d-%b-%Y")})
    out = out[out["old"] != out["new"]].drop_duplicates()
    return out.sort_values(["old", "date"]).reset_index(drop=True)


def canonical(symbol: pd.Series, date: pd.Series, changes: pd.DataFrame) -> pd.Series:
    """Today's symbol for each (symbol, date): follow each change that took effect after the row's date."""
    by_old = {s: (g["date"].to_numpy(dtype="datetime64[ns]"), g["new"].to_numpy())
              for s, g in changes.sort_values("date").groupby("old")}
    memo: dict = {}

    def resolve(s, d):
        key = (s, d)
        if key not in memo:
            out, when = s, d
            for _ in range(100):  # a chain is never this long; the bound only guards against a corrupt file
                if out not in by_old:
                    break
                dates, news = by_old[out]
                i = np.searchsorted(dates, when, side="right")
                if i == len(dates):
                    break
                out, when = news[i], dates[i]
            memo[key] = out
        return memo[key]

    sym = symbol.astype(str).to_numpy(dtype=object)
    when = pd.to_datetime(date).to_numpy(dtype="datetime64[ns]")
    out = sym.copy()
    groups = pd.Series(sym).groupby(sym).indices
    for s, rows in groups.items():
        if s not in by_old:
            continue
        dates, news = by_old[s]
        idx = np.searchsorted(dates, when[rows], side="right")
        u, inv = np.unique(idx, return_inverse=True)
        vals = np.array([s if i == len(dates) else resolve(news[i], dates[i]) for i in u], dtype=object)
        out[rows] = vals[inv]
    return pd.Series(out, index=symbol.index, name="symbol")
