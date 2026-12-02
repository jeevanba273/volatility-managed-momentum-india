"""Estimate the monthly one-way turnover of Indian momentum legs (cost-model input).

Approximation: current Nifty 500 constituents (niftyindices.com list), monthly adjusted closes from Yahoo Finance,
2009-2025, equal-weighted top and bottom 30% on the 12-2 month return. Current constituents ignore delisted stocks,
and equal weights and the absence of within-month drift differ from IIMA's value-weighted legs, so the estimate is
reported together with a sensitivity grid of 0.10, 0.30 and 0.50 (configs/default.yaml). Output: results/turnover.json.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import requests

from vmm import turnover as T

ROOT = Path(__file__).resolve().parents[1]
LIST_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"


def main() -> None:
    import yfinance as yf

    snapshot = ROOT / "data" / "raw" / "market" / "ind_nifty500list.csv"
    if not snapshot.exists():  # the list changes over time; keep the copy used so the estimate can be repeated
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(requests.get(LIST_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"}).text)
    members = pd.read_csv(snapshot)
    tickers = [f"{s.strip()}.NS" for s in members["Symbol"]]
    px = yf.download(tickers, start="2009-01-01", end="2026-01-01", interval="1mo", auto_adjust=True,
                     progress=False, threads=True)["Close"]
    px.index = px.index.to_period("M").to_timestamp(how="end").normalize()
    px = px.groupby(level=0).last()
    legs = T.momentum_legs(px, top=0.3, skip=1, lookback=12)
    summ = T.summarise(legs, start="2010-01-31")
    out = {
        "estimate_one_way_monthly": round(summ["mean_of_legs"], 4),
        "legs": summ,
        "n_tickers_requested": len(tickers),
        "n_tickers_with_prices": int(px.notna().any().sum()),
        "constituent_list": LIST_URL,
        "prices": "Yahoo Finance monthly adjusted closes (yfinance), 2009-2025",
        "computed": dt.date.today().isoformat(),
        "caveats": ["current constituents only (survivorship)", "equal-weighted legs", "no within-month drift",
                    "report results across one-way turnover 0.10-0.50 as well"],
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "turnover.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("estimate_one_way_monthly", "n_tickers_with_prices")}, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
