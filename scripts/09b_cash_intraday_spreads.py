"""Spreads of the futures book's stocks measured from one-minute bars: for every stock held in tier F, on each
month-end formation day and each roll day from 2016 to 2025, the Abdi-Ranaldo spread from consecutive one-minute
bars of the stock's cash-market price in the 15:00-15:30 window (when the futures settlement price is set) and over
the whole session; and, for comparison, the daily-data estimators of the near-month futures for the same
stock-months.

The one-minute bars are Kite Connect historical data (Zerodha), one parquet file per stock with columns date,
open, high, low, close, volume, in the folder named by the environment variable KITE_1M_DIR. They are licensed
and not redistributed; without them the stage is skipped.

Outputs: results/nse/intraday_spreads.parquet (stock-day estimates), results/nse/intraday_spreads.json (summary).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from vmm import spreads

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "results" / "nse"
START, END = "2016-01", "2025-12"


def target_days(fut: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Month-end trading days (the formation day of the next holding month) and roll days, 2016-2025."""
    days = pd.DatetimeIndex(fut["date"].unique()).sort_values()
    days = days[(days >= START) & (days <= END + "-31")]
    month_end = pd.Series(days).groupby(days.to_period("M")).max()
    rolls = pd.to_datetime(counts.loc[START:END, "roll_day"]).dropna()
    return pd.concat([pd.DataFrame({"date": month_end.to_numpy(), "kind": "month_end"}),
                      pd.DataFrame({"date": rolls.to_numpy(), "kind": "roll"})], ignore_index=True)


def main() -> None:
    src = os.environ.get("KITE_1M_DIR", "").strip()
    if not src or not Path(src).is_dir():
        print("KITE_1M_DIR not set or not a folder: intraday spreads skipped")
        return
    fut = pd.read_parquet(DERIVED / "nse_stock_futures.parquet")
    counts = pd.read_parquet(DERIVED / "stock_tiers" / "counts.parquet")
    w = pd.read_parquet(DERIVED / "stock_tiers" / "weights_F.parquet")
    held = w.ne(0.0)
    days = target_days(fut, counts)
    # stocks traded on each day: those held in the month before or after a month-end, or in the roll's month
    rows = []
    files = {p.stem: p for p in Path(src).glob("*.parquet")}
    for sym, path in sorted(files.items()):
        if sym not in held.columns or not held[sym].loc[START:END].any():
            continue
        bars = pd.read_parquet(path, columns=["date", "high", "low", "close", "volume"])
        bars = bars[bars["volume"] > 0]
        day = bars["date"].dt.tz_localize(None).dt.normalize()
        by_day = dict(tuple(bars.groupby(day)))
        for r in days.itertuples():
            m = r.date + pd.offsets.MonthEnd(0)
            months = [m, m + pd.offsets.MonthEnd(1)] if r.kind == "month_end" else [m]
            if not any(held.at[k, sym] for k in months if k in held.index):
                continue
            b = by_day.get(pd.Timestamp(r.date))
            if b is None:
                continue
            rows.append({"date": r.date, "kind": r.kind, "symbol": sym,
                         "spread_close": spreads.intraday_abdi_ranaldo(b, "15:00", "15:30"),
                         "spread_day": spreads.intraday_abdi_ranaldo(b, "09:30", "15:30"),
                         "bars_close": int((b["date"].dt.strftime("%H:%M") >= "15:00").sum())})
    est = pd.DataFrame(rows)
    est.to_parquet(OUT / "intraday_spreads.parquet")

    # daily-data estimators on the near-month futures for the same stock-months, for comparison
    near = fut[fut["expiry"] > fut["date"]]
    near = near[near["expiry"] == near.groupby(["symbol", "date"])["expiry"].transform("min")]
    daily = pd.DataFrame({"cs_clipped": spreads.monthly(near, by=["symbol", "expiry"]),
                          "cs_averaged": spreads.monthly(near, by=["symbol", "expiry"], clip_two_day=False),
                          "ar_clipped": spreads.monthly_abdi_ranaldo(near, by=["symbol", "expiry"]),
                          "ar_averaged": spreads.monthly_abdi_ranaldo(near, by=["symbol", "expiry"], clip_two_day=False)})
    me = est[est["kind"] == "month_end"].assign(month=lambda d: d["date"] + pd.offsets.MonthEnd(0))
    both = me.join(daily, on=["month", "symbol"], how="inner").dropna(subset=["spread_close"])
    held_sm = held.loc[START:END]
    n_held = int(held_sm.sum().sum())
    covered = me.dropna(subset=["spread_close"]).assign(m1=lambda d: d["month"] + pd.offsets.MonthEnd(1))
    covered_next = covered[[held.at[m, s] if m in held.index else False for m, s in zip(covered["m1"], covered["symbol"])]]
    half = lambda s: float(0.5 * s.median())  # noqa: E731
    by_year = me.dropna(subset=["spread_close"]).groupby(me["date"].dt.year)
    out = {"window": [START, END], "stock_days": int(len(est)), "symbols": int(est["symbol"].nunique()),
           "held_stock_months": n_held,
           "held_stock_months_measured_at_formation": int(len(covered_next)),
           "median_half_spread": {
               "month_end_15_00_15_30": half(me["spread_close"].dropna()),
               "month_end_whole_day": half(me["spread_day"].dropna()),
               "roll_15_00_15_30": half(est.loc[est["kind"] == "roll", "spread_close"].dropna())},
           "p90_half_spread_month_end_15_00_15_30": float(0.5 * me["spread_close"].dropna().quantile(0.9)),
           "median_half_spread_by_year_month_end_close": {int(y): half(g["spread_close"]) for y, g in by_year},
           "same_stock_months_daily_estimators_median_half": {k: half(both[k].dropna()) for k in
                                                              ("cs_clipped", "cs_averaged", "ar_clipped", "ar_averaged")},
           "same_stock_months_intraday_median_half": half(both["spread_close"]),
           "same_stock_months": int(len(both))}
    (OUT / "intraday_spreads.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
