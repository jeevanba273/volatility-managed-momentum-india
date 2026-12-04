"""Order-book snapshots from Kite Connect's quote endpoint (five price levels a side), used to check the spreads
estimated from one-minute bars against spreads actually quoted in the 15:00-15:30 settlement window."""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = 5
COLUMNS = (["time", "instrument", "last", "volume"]
           + [f"{side}_{k}_{i}" for side in ("bid", "ask") for k in ("", "qty") for i in range(1, LEVELS + 1)])
COLUMNS = [c.replace("__", "_") for c in COLUMNS]


def parse_quotes(resp: dict, ts: pd.Timestamp) -> pd.DataFrame:
    """One Kite quote response (instrument -> quote) as one row per instrument: last price, cumulative volume and
    the price and quantity of up to five levels on each side; a level that is empty or priced at zero is NaN."""
    rows = []
    for key, q in resp.items():
        row = {"time": ts, "instrument": key, "last": float(q.get("last_price") or np.nan),
               "volume": int(q.get("volume") or 0)}
        depth = q.get("depth") or {}
        for side, book in (("bid", depth.get("buy") or []), ("ask", depth.get("sell") or [])):
            for i in range(1, LEVELS + 1):
                lv = book[i - 1] if i <= len(book) else {}
                px = float(lv.get("price") or 0.0)
                row[f"{side}_{i}"] = px if px > 0 else np.nan
                row[f"{side}_qty_{i}"] = int(lv.get("quantity") or 0) if px > 0 else 0
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


AUCTION = (pd.Timestamp("2026-08-03"), pd.Timestamp("2026-12-06"))  # SEBI closing auction at 15:15 (Jan 2026 circular)


def continuous_window(market: str, day: pd.Timestamp) -> tuple[str, str]:
    """The part of the 15:00-15:30 settlement window with continuous trading. From 3 August to 6 December 2026
    continuous trading in stocks with derivatives ended at 15:15 and a closing auction followed, so the cash book
    after 15:15 is an auction book; their futures kept trading continuously to 15:40."""
    if market == "cash" and AUCTION[0] <= pd.Timestamp(day) <= AUCTION[1]:
        return ("15:00", "15:15")
    return ("15:00", "15:30")


def quoted_half_spreads(snaps: pd.DataFrame, until: str | None = None) -> pd.DataFrame:
    """Per instrument: the mean proportional half-spread (ask - bid) / (ask + bid) over the snapshots quoted on both
    sides and not crossed, and the number of such snapshots; with `until` (HH:MM), snapshots from that time on are
    left out."""
    if until is not None:
        t = pd.to_datetime(snaps["time"])
        snaps = snaps[t.dt.strftime("%H:%M") < until]
    bid, ask = snaps["bid_1"].astype(float), snaps["ask_1"].astype(float)
    ok = (bid > 0) & (ask > 0) & (ask >= bid)
    half = ((ask - bid) / (ask + bid)).where(ok)
    g = half.groupby(snaps["instrument"])
    return pd.DataFrame({"half_spread": g.mean(), "snapshots": ok.groupby(snaps["instrument"]).sum().astype(int)})
