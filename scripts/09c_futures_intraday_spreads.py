"""Spreads of single-stock futures measured from one-minute bars of the contracts the futures book trades. The bars
are ICICI Direct Breeze historical data of expired contracts (downloaded with scripts/11d_breeze_download.py): the near contract of a seeded sample of
the stocks in the book formed on each month-end (long or short) from 2011, and, when downloaded, the near and next contracts of a
sample of held stocks on each roll day. For each stock-day: the Abdi-Ranaldo spread from consecutive one-minute bars
in the 15:00-15:30 window (when the futures settlement price is set) and over the session, set beside the same
stock-days' cash-market spread (stage 09b, 2016-2025) and the daily-data estimators of the near futures.

The bars are licensed and not redistributed; without them the stage is skipped.

Outputs: results/nse/futures_intraday_spreads.parquet (stock-day estimates),
results/nse/futures_intraday_monthly.parquet (per holding month: median half-spread of the sampled stocks held in
it, and the number measured), results/nse/futures_intraday_spreads.json (summary).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vmm import spreads
from vmm.data import breeze_plan as BP
from vmm.data import symbols as S

ROOT = Path(__file__).resolve().parents[1]
BARS = ROOT / "data" / "raw" / "breeze" / "bars"
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "results" / "nse"
MIN_BARS = 10  # traded minutes in the 30-minute window for a stock-day to count as measured


def estimates() -> pd.DataFrame:
    rows = []
    for path in sorted(BARS.rglob("*.parquet")):
        date, symbol, expiry = path.stem.split("_")[0], "_".join(path.stem.split("_")[1:-1]), path.stem.split("_")[-1]
        bars = BP.to_bars(pd.read_parquet(path))
        out = {"date": pd.Timestamp(date), "symbol": symbol, "expiry": pd.Timestamp(expiry), "kind": path.parent.name,
               "bars_day": int(len(bars))}
        if len(bars):
            out |= spreads.intraday_summary(bars)
        else:
            out |= {"spread_close": np.nan, "spread_day": np.nan, "bars_close": 0, "volume_close": 0.0}
        rows.append(out)
    return pd.DataFrame(rows)


def main() -> None:
    if not BARS.is_dir():
        print("no Breeze bars: futures intraday spreads skipped")
        return
    est = estimates()
    est.to_parquet(OUT / "futures_intraday_spreads.parquet")
    me = est[est["kind"] == "month_end"].assign(month=lambda d: d["date"] + pd.offsets.MonthEnd(0))
    ok = me[me["bars_close"] >= MIN_BARS].dropna(subset=["spread_close"])
    half = lambda s: float(0.5 * s.median())  # noqa: E731

    # per holding month t: median half-spread of the sampled stocks of the book formed for t on the last trading day
    # of t-1 (long or short)
    monthly = ok.groupby("month")["spread_close"].agg(["median", "size"])
    monthly = pd.DataFrame({"median_half": 0.5 * monthly["median"], "n": monthly["size"]})
    monthly.index = monthly.index + pd.offsets.MonthEnd(1)
    monthly.rename_axis("holding_month").to_parquet(OUT / "futures_intraday_monthly.parquet")

    # the same stock-days in the cash market (one-minute cash bars, stage 09b)
    cash_path = OUT / "intraday_spreads.parquet"
    pair = {}
    if cash_path.exists():
        cash = pd.read_parquet(cash_path)
        cash = cash[(cash["kind"] == "month_end") & (cash["bars_close"] >= MIN_BARS)]
        both = ok.merge(cash[["date", "symbol", "spread_close"]], on=["date", "symbol"], suffixes=("", "_cash"))
        both = both.dropna(subset=["spread_close_cash"])
        pair = {"stock_days": int(len(both)), "futures_median_half": half(both["spread_close"]),
                "cash_median_half": half(both["spread_close_cash"]),
                "median_ratio_futures_to_cash": float((both["spread_close"] / both["spread_close_cash"])
                                                      .replace([np.inf, -np.inf], np.nan).median()),
                "share_futures_wider": float((both["spread_close"] > both["spread_close_cash"]).mean())}

    # daily-data estimators of the near futures in the same stock-months
    fut = pd.read_parquet(DERIVED / "nse_stock_futures.parquet")
    near = fut[fut["expiry"] > fut["date"]]
    near = near[near["expiry"] == near.groupby(["symbol", "date"])["expiry"].transform("min")]
    daily = pd.DataFrame({"cs_clipped": spreads.monthly(near, by=["symbol", "expiry"]),
                          "cs_averaged": spreads.monthly(near, by=["symbol", "expiry"], clip_two_day=False),
                          "ar_clipped": spreads.monthly_abdi_ranaldo(near, by=["symbol", "expiry"]),
                          "ar_averaged": spreads.monthly_abdi_ranaldo(near, by=["symbol", "expiry"],
                                                                      clip_two_day=False)})
    same = ok.join(daily, on=["month", "symbol"], how="inner")

    # stock-days for which Breeze returned no bars: how many belong to stocks renamed after the day (Breeze does not
    # serve their earlier contracts) or no longer in the derivatives segment by mid-2025
    changes = S.load_changes(ROOT / "data" / "raw" / "nse" / "ref" / "symbolchange.csv")
    renamed = changes.groupby("new")["date"].max()
    last = fut.groupby("symbol")["date"].max()
    none = est[est["bars_day"] == 0]
    later = none["symbol"].map(renamed) > none["date"]
    left = none["symbol"].map(last) < pd.Timestamp("2025-06-30")

    by_year = ok.groupby(ok["date"].dt.year)
    out = {"requested_month_end_stock_days": int(len(me)),
           "no_bars": int((me["bars_day"] == 0).sum()),
           f"measured_at_least_{MIN_BARS}_bars_in_window": int(len(ok)),
           "first_month": str(ok["date"].min().date()) if len(ok) else None,
           "last_month": str(ok["date"].max().date()) if len(ok) else None,
           "median_traded_minutes_in_window": float(ok["bars_close"].median()),
           "median_half_spread": {"month_end_15_00_15_30": half(ok["spread_close"]),
                                  "month_end_whole_day": half(ok["spread_day"].dropna())},
           "quantiles_half_spread_15_00_15_30": {q: float(0.5 * ok["spread_close"].quantile(q))
                                                 for q in (0.25, 0.75, 0.9)},
           "median_half_spread_by_year": {int(y): half(g["spread_close"]) for y, g in by_year},
           "measured_by_year": {int(y): int(len(g)) for y, g in by_year},
           "holding_months_measured": int(len(monthly)),
           "monthly_median_half_spread_quantiles": {q: float(monthly["median_half"].quantile(q))
                                                    for q in (0.1, 0.5, 0.9)},
           "same_stock_days_cash": pair,
           "same_stock_months_daily_estimators_median_half": {k: half(same[k].dropna()) for k in daily.columns},
           "same_stock_months_intraday_median_half": half(same["spread_close"]),
           "same_stock_months": int(len(same)),
           "requested_stock_days_all": int(len(est)), "no_bars_all": int(len(none)),
           "no_bars_renamed_later": int(later.sum()), "no_bars_left_segment": int((left & ~later).sum()),
           "no_bars_renamed_or_left": int((later | left).sum())}
    roll = est[est["kind"].str.startswith("roll") & (est["bars_close"] >= MIN_BARS)].dropna(subset=["spread_close"])
    if len(roll):
        out["roll_median_half_spread"] = {k: half(g["spread_close"]) for k, g in roll.groupby("kind")}
        # per month: median over the sampled stocks of the average half-spread of the expiring and the next contract
        both = roll.pivot_table(index=["date", "symbol"], columns="kind", values="spread_close").dropna()
        if {"roll_near", "roll_next"} <= set(both.columns):
            per = 0.25 * (both["roll_near"] + both["roll_next"])
            month = per.index.get_level_values("date") + pd.offsets.MonthEnd(0)
            rm = per.groupby(month).agg(["median", "size"]).rename(columns={"median": "median_half", "size": "n"})
            rm.rename_axis("holding_month").to_parquet(OUT / "futures_intraday_roll_monthly.parquet")
            out["roll_months_measured"] = int(len(rm))
            out["roll_monthly_median_half_spread"] = float(rm["median_half"].median())
            out["roll_stock_days_both_contracts"] = int(len(per))
            out["roll_median_half_spread_both_contracts"] = float(per.median())
            yr = per.index.get_level_values("date").year
            out["roll_median_half_spread_by_year"] = {int(y): float(g.median()) for y, g in per.groupby(yr)}
            out["roll_measured_by_year"] = {int(y): int(len(g)) for y, g in per.groupby(yr)}
    (OUT / "futures_intraday_spreads.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
