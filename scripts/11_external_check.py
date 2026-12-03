"""Check the adjusted NSE cash returns of every stock held in tier F against an independent source: Yahoo Finance
closes (adjusted for splits, not for dividends). Compares monthly returns on the stock-months held in the tier F
legs over the stock-level evaluation window, overall, in months with a price adjustment, and in months whose return
is extreme.

Outputs: results/nse/external_check.json, results/nse/external_mismatches.csv.
Yahoo closes are cached in data/raw/yahoo_check/close.parquet (not redistributed).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vmm import futures_tier as FT
from vmm import spreads
from vmm.config import load_config
from vmm.data import external as X
from vmm.evaluate import tests as T

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
CACHE = ROOT / "data" / "raw" / "yahoo_check" / "close.parquet"
OUT = ROOT / "results" / "nse"


def yahoo_close(symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """Daily closes from Yahoo Finance (NSE listing, suffix .NS), cached; symbols Yahoo does not have are absent."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    import yfinance as yf
    frames = []
    for i in range(0, len(symbols), 40):
        tickers = [f"{s}.NS" for s in symbols[i:i + 40]]
        d = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False, threads=True)
        c = d["Close"] if isinstance(d.columns, pd.MultiIndex) else d[["Close"]].set_axis(tickers, axis=1)
        frames.append(c.dropna(how="all", axis=1))
        time.sleep(2)
    close = pd.concat(frames, axis=1)
    close.columns = [c.removesuffix(".NS") for c in close.columns]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    close.to_parquet(CACHE)
    return close


def summary(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "mismatches"}


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    s0, s1 = cfg["sample"]["eval_start_stock"], cfg["sample"]["eval_end"]
    W = pd.read_parquet(DERIVED / "stock_tiers" / "weights_F.parquet").loc[s0:s1]
    held = W.ne(0.0)
    symbols = sorted(held.columns[held.any()])
    cash = pd.read_parquet(DERIVED / "nse_cash_eq.parquet")
    cash = cash[cash["symbol"].isin(symbols)]
    fac = pd.read_parquet(DERIVED / "price_factors.parquet")
    fs = pd.Series(fac["factor"].to_numpy(), index=pd.MultiIndex.from_frame(fac[["symbol", "date"]]))
    P = FT.month_end_prices(cash, fs)
    ours = (P / P.shift(1) - 1.0).reindex(index=held.index, columns=symbols)

    close = yahoo_close(symbols, "2008-11-01", "2026-01-10")
    theirs = X.monthly_returns_from_close(close)

    ev = fac.assign(month=fac["date"] + pd.offsets.MonthEnd(0))
    ev = ev[ev["symbol"].isin(symbols) & (ev["factor"] != 1.0)]
    event = pd.DataFrame(False, index=held.index, columns=symbols)
    source = {}
    for r in ev.itertuples():
        if r.month in event.index:
            event.loc[r.month, r.symbol] = True
            source[(r.month, r.symbol)] = r.source
    extreme = ours.abs() >= 0.30

    out = {"window": [s0, s1], "held_stock_months": int(held[symbols].sum().sum()),
           "symbols_held": len(symbols), "symbols_on_yahoo": int(len(set(close.columns) & set(symbols))),
           "all_held": summary(X.compare(ours, theirs, held[symbols])),
           "held_with_adjustment": summary(X.compare(ours, theirs, held[symbols] & event)),
           "held_extreme": summary(X.compare(ours, theirs, held[symbols] & extreme))}
    mm = X.compare(ours, theirs, held[symbols])["mismatches"]
    mm["adjustment_source"] = [source.get((m, s), "") for m, s in zip(mm["month"], mm["symbol"])]
    mm["weight_in_F"] = [float(W.loc[m, s]) for m, s in zip(mm["month"], mm["symbol"])]
    mm.to_csv(OUT / "external_mismatches.csv", index=False)
    out["mismatches_over_5pct"] = int(len(mm))
    out["mismatches_by_adjustment_source"] = {k or "none": int(v) for k, v in
                                              mm["adjustment_source"].value_counts().items()}
    # The stocks behind tier F's worst months: are any of the largest losses data errors?
    cm = pd.read_parquet(ROOT / "results" / "crash" / "crash_months_futures.parquet").index
    R = pd.read_parquet(DERIVED / "stock_tiers" / "stock_returns_F.parquet")
    audit = X.crash_audit(W[symbols], R.reindex(index=W.index, columns=symbols), ours,
                          theirs.reindex(index=held.index, columns=symbols), source,
                          [m for m in cm if m in W.index], top=5)
    audit.to_csv(OUT / "crash_audit.csv", index=False)
    on_yahoo = audit["yahoo_minus_ours"].notna()
    loss = audit.groupby("month").agg(top=("contribution", "sum"), book=("book_return", "first"))
    out["crash_audit"] = {"months": int(audit["month"].nunique()), "stock_months": int(len(audit)),
                          "on_yahoo": int(on_yahoo.sum()),
                          "within_1pp": int((audit.loc[on_yahoo, "yahoo_minus_ours"].abs() <= 0.01).sum()),
                          "over_5pp": int((audit.loc[on_yahoo, "yahoo_minus_ours"].abs() > 0.05).sum()),
                          "max_abs_diff": float(audit.loc[on_yahoo, "yahoo_minus_ours"].abs().max()),
                          "with_adjustment": int((audit["adjustment"] != "").sum()),
                          "losers_share": float((audit["leg"] == "losers").mean()),
                          "median_share_of_month_loss": float((loss["top"] / loss["book"]).median())}
    # How much the mismatching stock-months could move tier F: their weighted contribution per month.
    contrib = (mm["weight_in_F"] * mm["diff"]).groupby(mm["month"]).sum()
    out["max_abs_monthly_effect_on_tier_F"] = float(contrib.abs().max()) if len(contrib) else 0.0
    out["months_with_effect_over_0.5pct"] = int((contrib.abs() > 0.005).sum())
    # Sensitivity of the tier F result, with the exposures held fixed: (a) Yahoo returns wherever Yahoo has the
    # stock-month; (b) the raw price move kept on every zero-return (demerger, rights) ex-date, as if the value
    # passed to shareholders were lost.
    ret = pd.read_parquet(ROOT / "results" / "returns_F.parquet").loc[s0:s1]
    flat = fac[(fac["source"] == "zero_return") & fac["symbol"].isin(symbols)]
    fprod = (flat.assign(month=flat["date"] + pd.offsets.MonthEnd(0)).groupby(["month", "symbol"])["factor"].prod()
             .unstack().reindex(index=held.index, columns=symbols))
    deltas = {"baseline": pd.DataFrame(0.0, index=held.index, columns=symbols),
              "yahoo_where_available": (theirs.reindex(index=held.index, columns=symbols) - ours),
              "zero_return_days_at_raw_price": ((1.0 + ours) * fprod - 1.0 - ours)}
    out["sensitivity_tier_F"] = {}
    for name, delta in deltas.items():
        eff = X.portfolio_effect(W[symbols], delta).reindex(ret.index).fillna(0.0)
        u = ret["unmanaged|net"] + eff
        b = ret["bsc_rv126|net"] + ret["bsc_rv126|w"] * eff
        sr = lambda x: float(np.sqrt(12) * x.mean() / x.std())  # noqa: E731
        out["sensitivity_tier_F"][name] = {
            "sharpe_bsc": sr(b), "sharpe_unmanaged": sr(u), "sr_diff_boot_p": T.sharpe_diff_boot(b, u, reps=10000, seed=0),
            "max_abs_monthly_effect": float(eff.abs().max()), "stock_months_changed": int(delta.fillna(0.0).ne(0.0)
                                                                                         .where(held[symbols]).sum().sum())}
    # The futures returns that tier F earns against the same stocks' adjusted cash returns: they should differ only
    # by the cost of carry (about the cash rate less the dividend yield) and the change in the basis.
    fut_ret = pd.read_parquet(DERIVED / "stock_tiers" / "stock_returns_F.parquet").reindex(index=held.index,
                                                                                           columns=symbols)
    fc = X.compare(fut_ret, ours, held[symbols], big=0.02)
    out["futures_vs_cash"] = {k: v for k, v in fc.items() if k != "mismatches"}
    out["futures_vs_cash"]["median_diff"] = float((fut_ret - ours).where(held[symbols]).stack().median())
    out["futures_vs_cash"]["share_within_2pct"] = out["futures_vs_cash"].pop("share_within_5pct")
    # The two high-low spread estimators on the near-month futures of the stocks held, measured in the formation
    # month as in the cost stress: Corwin-Schultz and Abdi-Ranaldo, median half-spread over held stock-months.
    fut = pd.read_parquet(DERIVED / "nse_stock_futures.parquet")
    near = fut[(fut["expiry"] > fut["date"]) & fut["symbol"].isin(symbols)]
    near = near[near["expiry"] == near.groupby(["symbol", "date"])["expiry"].transform("min")]
    cs = spreads.monthly(near, by=["symbol", "expiry"])
    ar = spreads.monthly_abdi_ranaldo(near, by=["symbol", "expiry"])
    held_prev = {(t - pd.offsets.MonthEnd(1), s) for t, s in W.stack()[W.stack() != 0].index}
    cs_h = cs[[k in held_prev for k in cs.index]]
    ar_h = ar[[k in held_prev for k in ar.index]]
    cs_a = spreads.monthly(near, by=["symbol", "expiry"], clip_two_day=False)
    ar_a = spreads.monthly_abdi_ranaldo(near, by=["symbol", "expiry"], clip_two_day=False)
    cs_ah = cs_a[[k in held_prev for k in cs_a.index]]
    ar_ah = ar_a[[k in held_prev for k in ar_a.index]]
    # Daily volatility of the held stocks' near-month futures in the month they are traded, and what each estimator
    # reports for simulated prices with that volatility and no spread at all (its noise floor).
    nr = near.sort_values(["symbol", "expiry", "date"])
    lr = np.log(nr["close"].where(nr["close"] > 0)).groupby([nr["symbol"], nr["expiry"]]).diff()
    vol = lr.groupby([nr["date"] + pd.offsets.MonthEnd(0), nr["symbol"]]).std()
    vol_h = vol[[k in held_prev for k in vol.index]]
    noise = spreads.simulate_estimators(float(vol_h.median()), 0.0, months=500, seed=0)
    out["spread_estimators_near_futures"] = {
        "stock_months": int(len(ar_h)), "corwin_schultz_median_half_spread": float(0.5 * cs_h.median()),
        "abdi_ranaldo_median_half_spread": float(0.5 * ar_h.median()),
        "abdi_ranaldo_mean_half_spread": float(0.5 * ar_h.mean()),
        "abdi_ranaldo_share_zero": float((ar_h == 0).mean()),
        "corwin_schultz_averaged_median_half_spread": float(0.5 * cs_ah.median()),
        "abdi_ranaldo_averaged_median_half_spread": float(0.5 * ar_ah.median()),
        "corwin_schultz_averaged_share_zero": float((cs_ah == 0).mean()),
        "abdi_ranaldo_averaged_share_zero": float((ar_ah == 0).mean()),
        "held_daily_vol_median": float(vol_h.median()),
        "noise_floor_half_spread_at_zero_spread": {k: 0.5 * v for k, v in noise.items()}}
    # Held contracts that stopped trading before the month's end (held at their last settlement price).
    drop = X.held_without_last_price(W, fut)
    out["held_contract_stopped_before_month_end"] = {
        "stock_months": int(len(drop)), "short_leg": int((drop["weight"] < 0).sum()),
        "long_leg": int((drop["weight"] > 0).sum()), "max_abs_weight": float(drop["weight"].abs().max()) if len(drop) else 0.0,
        "cases": [f"{m:%Y-%m} {s}" for m, s in zip(drop["month"], drop["symbol"])]}
    (OUT / "external_check.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
