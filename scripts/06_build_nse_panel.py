"""Build stock-level panels from the NSE files downloaded by stage 05, then the stock-level momentum tiers.

Every row carries the symbol the company trades under today (column `symbol`) and the symbol in that day's file
(`nse_symbol`), so a renamed stock keeps one price history and matches NSE's corporate-action records.

Outputs (data/derived/, not redistributed):
  nse_cash_eq.parquet          date, symbol, nse_symbol, open, close, prev_close, value  (EQ series)
  nse_stock_futures.parquet    date, symbol, nse_symbol, expiry, settle, close, open_interest, chg_oi, contracts
  nse_ban.parquet              date, symbol  (securities in the derivatives ban period)
  price_factors.parquet        symbol, date, factor, source  (futures, zero_return, record, detected)
  stock_tiers/                 tiers F, FL, FH (vmm.futures_tier): daily, monthly, holdings, counts, hedge beta
and, in results/nse/, adjustment_check.json (how the sources agree), records_not_confirmed.csv (records whose stock
did not open at the adjusted price), extreme_returns.csv (the largest adjusted one-day moves of stocks with
futures, for inspection), stock_tiers_check.json (stock counts, return statistics, link to the IIMA tiers, and the
Corwin-Schultz half-spread of the stocks the tiers trade, by year) and spreads_monthly.parquet.
Usage: python scripts/06_build_nse_panel.py [--from-panels | --tiers-only]
  --from-panels reuses the saved panels and rebuilds the factors and tiers; --tiers-only rebuilds only the tiers.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vmm import futures_tier as FT
from vmm import pipeline as PL
from vmm import spreads
from vmm.config import load_config
from vmm.data import corpactions as CA
from vmm.data import inputs, nse, panel
from vmm.data import symbols as S

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "nse"
REF = RAW / "ref"
OUT = ROOT / "data" / "derived"
RES = ROOT / "results" / "nse"
RECORDS_FROM = pd.Timestamp("2006-01-01")  # NSE's corporate-action records are sparse before 2006
# From 2017 NSE often, and from 2020 always, reports the change in open interest against the unadjusted figure, so
# the futures factor shows no adjustment on most later ex-dates; the checks below are split at that point.
OI_UNADJUSTED_FROM = pd.Timestamp("2017-01-01")
STANDARD = np.array(panel.STANDARD_RATIOS + (1 / 6, 0.75, 0.8))


def _concat(paths, parse) -> pd.DataFrame:
    parts = []
    for i, p in enumerate(paths):
        try:
            parts.append(parse(p.read_bytes()))
        except Exception as e:  # an unreadable file is reported, not silently skipped
            print(f"  could not parse {p.name}: {e}")
        if i % 500 == 0:
            print(f"  {i}/{len(paths)}", flush=True)
    return pd.concat(parts, ignore_index=True)


def _rename(df: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"symbol": "nse_symbol"})
    df.insert(1, "symbol", S.canonical(df["nse_symbol"], df["date"], changes).to_numpy())
    return df


def _near(a: pd.Series, b: pd.Series, days: int = 3) -> np.ndarray:
    """Whether each (symbol, date) of `a` has an entry of `b` for the same symbol within `days` calendar days."""
    by = pd.Series(b.index.get_level_values(1), index=b.index.get_level_values(0))
    by = {s: g.to_numpy(dtype="datetime64[ns]") for s, g in by.groupby(level=0)}
    w = np.timedelta64(days, "D")
    return np.array([s in by and bool((np.abs(by[s] - np.datetime64(d, "ns")) <= w).any()) for s, d in a.index],
                    dtype=bool)


def _share(x) -> float | None:
    x = np.asarray(x, dtype=bool)
    return round(float(x.mean()), 4) if len(x) else None


def _periods(s: pd.Series) -> dict:
    d = s.index.get_level_values(1)
    return {"2003-2005": s[d < RECORDS_FROM], "2006-2016": s[(d >= RECORDS_FROM) & (d < OI_UNADJUSTED_FROM)],
            "2017-": s[d >= OI_UNADJUSTED_FROM]}


def build_tiers() -> None:
    """Tiers F, FL and FH from the saved panels and factors."""
    t0 = time.time()
    cfg = load_config(ROOT / "configs" / "default.yaml")
    sc = cfg["stock_tiers"]
    data = inputs.load_study_data(cfg, ROOT)
    cash = pd.read_parquet(OUT / "nse_cash_eq.parquet")
    fut = pd.read_parquet(OUT / "nse_stock_futures.parquet")
    ban = pd.read_parquet(OUT / "nse_ban.parquet")
    fac = pd.read_parquet(OUT / "price_factors.parquet")
    fs = pd.Series(fac["factor"].to_numpy(), index=pd.MultiIndex.from_frame(fac[["symbol", "date"]]))
    t = FT.build(cash, fut, fs, ban, data["factors"].RF, PL.hedge_market(data), sc["start"], sc["end"],
                 sc["leg_fraction"], sc["min_signal_months"])
    inputs.save_stock_tiers(t, OUT / "stock_tiers")
    m, c = t["monthly"], t["counts"]
    iima = PL.monthly_bases(data, cfg).reindex(m.index)
    both = pd.concat([m["F"], iima["tier2"], iima["tier1"]], axis=1).dropna()
    near = fut[fut["expiry"] > fut["date"]]
    near = near[near["expiry"] == near.groupby(["symbol", "date"])["expiry"].transform("min")]
    sp_f = spreads.monthly(near, by=["symbol", "expiry"])
    sp_c = spreads.monthly(cash[cash["symbol"].isin(set(fut["symbol"]))], by=["symbol"])
    pd.concat({"futures_near": sp_f, "cash": sp_c}, axis=1).to_parquet(RES / "spreads_monthly.parquet")
    half = pd.DataFrame({"F_futures": spreads.leg_half_spreads(t["holdings"]["F"]["weights"], sp_f),
                         "FL_cash": spreads.leg_half_spreads(t["holdings"]["FL"]["weights"], sp_c)})
    report = {
        "months": int(m["F"].notna().sum()), "first": str(m.index.min().date()), "last": str(m.index.max().date()),
        "stocks_with_futures": {"min": int(c["with_futures"].min()), "median": float(c["with_futures"].median()),
                                "max": int(c["with_futures"].max())},
        "stocks_per_leg": {"winners_median": float(c["winners"].median()), "losers_median": float(c["losers"].median()),
                           "winners_min": int(c["winners"].min()), "losers_min": int(c["losers"].min())},
        "months_with_a_name_kept_out_by_ban": int((c["kept_out_by_ban"] > 0).sum()),
        "mean_ann": {k: float(12 * m[k].mean()) for k in m}, "vol_ann": {k: float(np.sqrt(12) * m[k].std()) for k in m},
        "corr_F_with_iima_tier2": float(both.iloc[:, 0].corr(both.iloc[:, 1])),
        "corr_F_with_iima_tier1": float(both.iloc[:, 0].corr(both.iloc[:, 2])),
        "half_spread_pct_median": {k: round(100 * float(half[k].median()), 4) for k in half},
        "half_spread_pct_by_year": {k: {str(y): round(100 * float(v), 4) for y, v in
                                        half[k].groupby(half.index.year).median().items()} for k in half},
        "seconds": round(time.time() - t0),
    }
    (RES / "stock_tiers_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def parse_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cash, futures and ban-list panels from the raw files, saved to data/derived."""
    changes = S.load_changes(REF / "symbolchange.csv")
    print("cash files")
    cash = _concat(sorted((RAW / "cm").rglob("*.zip")), nse.parse_cash)
    cash = cash[cash.series == "EQ"].drop(columns="series").drop_duplicates(["symbol", "date"])
    cash = _rename(cash, changes).drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
    cash.to_parquet(OUT / "nse_cash_eq.parquet", index=False)
    print("futures files")
    fut = _concat(sorted((RAW / "fo").rglob("*.zip")), nse.parse_futures)
    fut = _rename(fut, changes).drop_duplicates(["symbol", "expiry", "date"])
    fut.to_parquet(OUT / "nse_stock_futures.parquet", index=False)
    bans = []
    for p in sorted((RAW / "ban").rglob("*.csv")):
        try:
            d, syms = nse.parse_ban(p.read_text(errors="replace"))
            bans += [{"date": pd.Timestamp(d), "nse_symbol": s} for s in syms]
        except Exception as e:
            print(f"  could not parse {p.name}: {e}")
    ban = _rename(pd.DataFrame(bans, columns=["date", "nse_symbol"]).rename(columns={"nse_symbol": "symbol"}),
                  changes)
    ban.to_parquet(OUT / "nse_ban.parquet", index=False)
    return cash, fut, ban


def main(reparse: bool = True) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    changes = S.load_changes(REF / "symbolchange.csv")
    if reparse:
        cash, fut, ban = parse_panels()
    else:
        cash, fut, ban = (pd.read_parquet(OUT / f) for f in ("nse_cash_eq.parquet", "nse_stock_futures.parquet",
                                                            "nse_ban.parquet"))

    # Price-adjustment factors from the three sources.
    calendar = pd.Index(cash["date"].unique()).union(pd.Index(fut["date"].unique()))
    fut_f = panel.futures_factors(fut, calendar)
    actions = CA.load_actions(sorted(REF.glob("corporate_actions_*.json")), None)
    rec = panel.align_to_trading_days(CA.price_factors(actions), cash)
    rec_ok = panel.confirmed_by_open(rec, cash)
    fo_syms = set(fut["symbol"].unique())
    det = panel.detect_factors(cash[cash["symbol"].isin(fo_syms)].assign(series="EQ"))
    det.index = det.index.set_names(["symbol", "date"])
    resets = panel.futures_resets(fut, calendar)
    arr = pd.Series(1.0, index=CA.zero_return_dates(actions))
    arr_days = panel.align_to_trading_days(arr, cash, max_days=30).index  # demergers can suspend trading
    demergers = panel.flat_factors(cash, resets.union(arr_days))
    factors = panel.combine_factors(fut_f, rec_ok, det, detect_before=RECORDS_FROM, demergers=demergers)
    factors.to_parquet(OUT / "price_factors.parquet", index=False)
    c = cash.sort_values(["symbol", "date"])
    gap = pd.Series((c["open"] / c.groupby("symbol")["close"].shift(1)).to_numpy(),
                    index=pd.MultiIndex.from_frame(c[["symbol", "date"]]))
    unconf = rec[~rec.index.isin(rec_ok.index)].rename("record").to_frame()
    unconf["open_gap"] = gap.reindex(unconf.index).to_numpy()
    unconf["futures_factor"] = fut_f.reindex(unconf.index).to_numpy()
    unconf.reset_index().to_csv(RES / "records_not_confirmed.csv", index=False)

    # How the sources agree, on the days the exchange's own futures adjustment is observed.
    adj = fut_f[fut_f != 1.0]
    rec_obs = rec[rec.index.isin(fut_f.index)]
    det_obs = det[det.index.isin(fut_f.index)]
    rec_check, det_check = {}, {}
    for k, r in _periods(rec_obs).items():
        f = fut_f.reindex(r.index)
        rec_check[k] = {"records_on_futures_days": int(len(r)),
                        "share_matching_futures_factor": _share((r / f - 1).abs() <= 0.02),
                        "share_where_futures_show_no_adjustment": _share(f == 1.0)}
    for k, a in _periods(adj[adj <= 0.70]).items():
        rec_check[k]["futures_adjustments_of_30pct_or_more"] = int(len(a))
        rec_check[k]["share_with_a_record_within_3_days"] = _share(_near(a, rec))
    for k, dd in _periods(det_obs).items():
        f = fut_f.reindex(dd.index)
        det_check[k] = {"detections_on_futures_days": int(len(dd)),
                        "share_confirmed_by_futures": _share((dd / f - 1).abs() <= 0.02),
                        "share_where_futures_show_no_adjustment": _share(f == 1.0)}
    for k, a in _periods(adj[adj <= 0.70]).items():
        det_check[k]["share_of_futures_adjustments_detected"] = _share(_near(a, det))

    # Largest adjusted one-day moves of stocks with futures, to inspect by hand.
    fs = pd.Series(factors["factor"].to_numpy(),
                   index=pd.MultiIndex.from_frame(factors[["symbol", "date"]]))
    fs = fs.groupby(level=[0, 1]).prod()
    ret = panel.daily_returns(cash[cash["symbol"].isin(fo_syms)].assign(series="EQ"), fs)
    big = ret[ret.abs() > 0.30].rename("ret").reset_index()
    big["source_within_3_days"] = [", ".join(sorted(set(factors.loc[(factors.symbol == s) &
                                   ((factors.date - d).abs() <= pd.Timedelta(days=3)), "source"])))
                                   for s, d in zip(big.symbol, big.date)]
    big.sort_values("ret").to_csv(RES / "extreme_returns.csv", index=False)

    renamed = cash["symbol"] != cash["nse_symbol"]
    report = {
        "cash_rows": int(len(cash)), "cash_days": int(cash["date"].nunique()),
        "first_day": str(cash["date"].min().date()), "last_day": str(cash["date"].max().date()),
        "futures_rows": int(len(fut)), "futures_symbols": int(len(fo_syms)), "ban_rows": int(len(ban)),
        "symbol_changes_in_file": int(len(changes)),
        "cash_rows_under_an_older_symbol": int(renamed.sum()),
        "stocks_with_an_older_symbol": int(cash.loc[renamed, "symbol"].nunique()),
        "futures_factor": {
            "stock_days_observed": int(len(fut_f)), "adjustments": int(len(adj)),
            "adjustments_of_30pct_or_more": int((adj <= 0.70).sum()),
            "share_of_those_at_a_standard_ratio": _share(
                np.min(np.abs(adj[adj <= 0.70].to_numpy()[:, None] / STANDARD[None, :] - 1), axis=1) <= 0.01)},
        "records": {"price_factors": int(len(CA.price_factors(actions))), "aligned": int(len(rec)),
                    "confirmed_by_the_opening_gap": int(len(rec_ok)),
                    "unparseable_actions": int(len(CA.unparseable(actions))),
                    "demergers_and_arrangements": int(len(arr)), "aligned_arrangements": int(len(arr_days))},
        "futures_resets": {"days": int(len(resets)),
                           "share_with_an_arrangement_record_within_3_days": _share(
                               _near(pd.Series(1.0, index=resets), pd.Series(1.0, index=arr_days)))},
        "records_vs_futures": rec_check, "detector_vs_futures": det_check,
        "factors_used": {f"{src} {k}": int(len(g)) for src, s in factors.groupby("source")
                         for k, g in _periods(pd.Series(1, index=pd.MultiIndex.from_frame(s[["symbol", "date"]]))).items()},
        "adjusted_moves_over_30pct_futures_stocks": int(len(big)),
        "seconds": round(time.time() - t0),
    }
    (RES / "adjustment_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    if "--tiers-only" not in sys.argv:
        main(reparse="--from-panels" not in sys.argv)
    build_tiers()
