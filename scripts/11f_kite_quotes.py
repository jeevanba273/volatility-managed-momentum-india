"""Record the order book (five levels a side) of every near-month single-stock futures contract and its cash stock
from Kite Connect's quote endpoint during the 15:00-15:30 settlement window of one trading day, then compare the
spreads quoted with the Abdi-Ranaldo spreads estimated from the same day's one-minute bars of the same instruments
(the estimator used for the 2011-2025 history in stages 09b and 09c). Both use only the continuous part of the
window: from 3 August to 6 December 2026 the cash market of stocks with derivatives moved to a closing auction at
15:15, so cash stops at 15:15 on those days while futures, which traded continuously to 15:40, keep 15:00-15:30.

Read-only; needs KITE_API_KEY and the day's KITE_ACCESS_TOKEN in the environment and a Kite Connect subscription.
Start it before the window opens; it waits for --start. The snapshots are licensed data, saved under
data/raw/kite/quotes/<day>/ and not redistributed. Outputs: results/nse/quote_check.parquet (per instrument) and
results/nse/quote_check.json (summary).

Usage: python scripts/11f_kite_quotes.py [--start 15:00] [--end 15:30] [--gap 1.1] [--compare-only]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from kiteconnect import KiteConnect

from vmm import spreads
from vmm.data import kite_download as KD
from vmm.data import quotes as Q

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kite" / "quotes"
OUT = ROOT / "results" / "nse"
BATCH = 500  # instruments per quote request (Kite's limit)
MIN_BARS = 10


def instruments(kite) -> pd.DataFrame:
    """The near-month contract of every stock with live futures, and the stock's cash listing."""
    today = dt.date.today()
    near = {}
    for i in KD.stock_futures(kite.instruments("NFO")):
        if i["expiry"] >= today and (i["name"] not in near or i["expiry"] < near[i["name"]]["expiry"]):
            near[i["name"]] = i
    cash = {i["tradingsymbol"]: i for i in kite.instruments("NSE") if i.get("instrument_type") == "EQ"}
    rows = []
    for name, f in sorted(near.items()):
        rows.append({"key": f"NFO:{f['tradingsymbol']}", "name": name, "market": "futures",
                     "token": int(f["instrument_token"]), "expiry": str(f["expiry"])})
        if name in cash:
            rows.append({"key": f"NSE:{name}", "name": name, "market": "cash",
                         "token": int(cash[name]["instrument_token"]), "expiry": ""})
    return pd.DataFrame(rows)


def record(kite, keys: list[str], start: dt.datetime, end: dt.datetime, gap: float, folder: Path) -> int:
    """Poll the quote endpoint from start to end, at most one request every `gap` seconds; write a file a minute."""
    while (wait := (start - dt.datetime.now()).total_seconds()) > 0:
        time.sleep(min(wait, 30.0))
    buf, flushed, last_call, n = [], time.monotonic(), 0.0, 0

    def flush() -> None:
        nonlocal buf, flushed
        if buf:
            pd.concat(buf, ignore_index=True).to_parquet(folder / f"{dt.datetime.now():%H%M%S}.parquet")
            buf = []
        flushed = time.monotonic()

    while dt.datetime.now() < end:
        for b in range(0, len(keys), BATCH):
            time.sleep(max(0.0, gap - (time.monotonic() - last_call)))
            last_call = time.monotonic()
            try:
                resp = kite.quote(keys[b:b + BATCH])
            except Exception as e:  # network errors and rate limits: skip this snapshot
                print("quote request failed:", type(e).__name__)
                continue
            buf.append(Q.parse_quotes(resp, pd.Timestamp(dt.datetime.now())))
            n += 1
        if time.monotonic() - flushed >= 60.0:
            flush()
    flush()
    return n


def compare(kite, inst: pd.DataFrame, folder: Path, day: dt.date) -> dict:
    snaps = pd.concat([pd.read_parquet(p) for p in sorted(folder.glob("*.parquet"))], ignore_index=True)
    quoted, rows, windows = {}, [], {}
    for r in inst.itertuples():
        # only the continuous part of the window: cash stopped at 15:15 while the 2026 closing auction ran
        start, end = Q.continuous_window(r.market, pd.Timestamp(day))
        windows[r.market] = f"{start}-{end}"
        if end not in quoted:
            quoted[end] = Q.quoted_half_spreads(snaps, until=end)
        q = quoted[end]
        bars = KD.minute_bars(kite, r.token, day, day)
        bars = bars[bars["volume"] > 0] if len(bars) else bars
        if len(bars):
            t = bars["date"].dt.strftime("%H:%M")
            n, ar = int(((t >= start) & (t < end)).sum()), spreads.intraday_abdi_ranaldo(bars, start, end)
        else:
            n, ar = 0, np.nan
        rows.append({"key": r.key, "name": r.name, "market": r.market, "window": f"{start}-{end}",
                     "quoted_half": float(q["half_spread"].get(r.key, np.nan)),
                     "snapshots": int(q["snapshots"].get(r.key, 0)), "ar_half": 0.5 * ar, "bars_close": n})
    d = pd.DataFrame(rows)
    d.to_parquet(OUT / "quote_check.parquet")
    out = {"day": day.isoformat(), "snapshots": int(snaps["time"].nunique()), "instruments": int(len(d)),
           "windows": windows}
    for m, g in d.groupby("market"):
        ok = g[(g["bars_close"] >= MIN_BARS) & (g["snapshots"] > 0)].dropna(subset=["quoted_half", "ar_half"])
        out[m] = {"instruments": int(len(ok)), "median_quoted_half": float(ok["quoted_half"].median()),
                  "median_minute_bar_half": float(ok["ar_half"].median()),
                  "median_ratio_minute_bar_to_quoted": float((ok["ar_half"] / ok["quoted_half"])
                                                             .replace([np.inf, -np.inf], np.nan).median()),
                  "rank_correlation": float(ok["ar_half"].corr(ok["quoted_half"], method="spearman")),
                  "mean_quoted_half": float(ok["quoted_half"].mean()),
                  "mean_minute_bar_half": float(ok["ar_half"].mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="15:00")
    ap.add_argument("--end", default="15:30")
    ap.add_argument("--gap", type=float, default=1.1, help="seconds between quote requests (Kite allows 1 a second)")
    ap.add_argument("--compare-only", action="store_true")
    args = ap.parse_args()
    kite = KiteConnect(api_key=os.environ["KITE_API_KEY"])
    kite.set_access_token(os.environ["KITE_ACCESS_TOKEN"])
    day = dt.date.today()
    folder = RAW / day.isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    inst = instruments(kite)
    inst.to_parquet(folder.parent / f"{day.isoformat()}_instruments.parquet")
    if not args.compare_only:
        at = lambda hhmm: dt.datetime.combine(day, dt.time.fromisoformat(hhmm))  # noqa: E731
        n = record(kite, inst["key"].tolist(), at(args.start), at(args.end), args.gap, folder)
        print(f"{n} quote requests for {len(inst)} instruments")
    out = compare(kite, inst, folder, day)
    (OUT / "quote_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
