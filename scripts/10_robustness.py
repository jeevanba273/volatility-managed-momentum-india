"""Robustness runs around the headline specification. Outputs in results/robust/:

drift.json, drift_headline.parquet        2025-09 release against 2025-12 (factor agreement, headline result)
no_survivorship.parquet                   files without IIMA's survivorship adjustment
target_cap.parquet                        volatility targets and leverage caps
rebalance_refit.parquet                   quarterly rebalancing; monthly instead of annual refits
costs_turnover.parquet                    cost scenarios x leg turnover, every tier
subperiods.parquet                        1994-2003, 2004-2014, 2015-2025
momentum_index.json, momentum_index.parquet  Nifty200 Momentum 30 against the tier-3 winners leg
index_managed.parquet                     volatility management of the investable index

Uses the forecasts and weights saved by scripts/07_run_study.py; recomputes only what a check changes.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vmm import benchmarks as B
from vmm import costs as C
from vmm import futures_tier as FT
from vmm import pipeline as PL
from vmm import portfolio as P
from vmm import recipes as R
from vmm import robustness as RB
from vmm import spreads
from vmm.config import load_config
from vmm.data.iima import to_monthly
from vmm.data.inputs import load_stock_tiers, load_study_data
from vmm.data.market import index_returns
from vmm.forecasters import econometric
from vmm.forecasters.simple import rolling_rv

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "robust"
DERIVED = ROOT / "data" / "derived"

MAIN = ["bsc_rv126", "dm_rt", "cowy"]


def setup(data: dict, cfg: dict) -> dict:
    """The main run's inputs for the IIMA tiers (buy-and-hold monthly returns, leg-reset trades, hedge ratio)."""
    f = data["factors"]
    return {**PL.iima_inputs(data, cfg), "mkt_total": f.MF + f.RF}


def light_weights(r: pd.Series, base_m: pd.Series, mkt_total: pd.Series, cfg: dict, dm: bool = True) -> pd.DataFrame:
    """Headline weights only: BSC on the 126-day forecast, real-time DM and the unmanaged factor."""
    tgt, cap = cfg["strategy"]["target_ann"], cfg["strategy"]["cap"]
    W = {"bsc_rv126": R.bsc_weights(rolling_rv(126)(r), tgt, cap), "unmanaged": pd.Series(1.0, index=base_m.index)}
    if dm:
        W["dm_rt"] = R.dm_weights(r, base_m, mkt_total, realtime=True, target_ann=tgt, cap=cap)
    return pd.DataFrame(W).reindex(base_m.index)


def tier1_returns(data: dict, cfg: dict, schedule, dm: bool = True) -> pd.DataFrame:
    s = setup(data, cfg)
    r = s["daily"]["tier1"]
    base_m = s["bases"]["tier1"]
    W = light_weights(r, base_m, s["mkt_total"], cfg, dm)
    return PL.tier_returns("tier1", base_m, W, cfg, schedule, **s["kw"]["tier1"])


def eval_window(cfg: dict) -> tuple[str, str]:
    return cfg["sample"]["eval_start"], cfg["sample"]["eval_end"]


def drift(cfg: dict, schedule, reps: int) -> None:
    new = load_study_data(cfg, ROOT)
    c_old = copy.deepcopy(cfg)
    c_old["data"]["release"] = cfg["data"]["drift_release"]
    old = load_study_data(c_old, ROOT)
    rep = {k: RB.drift_report(new["factors"][k], old["factors"][k]) for k in ("WML", "MF", "SMB", "HML")}
    rep["legs"] = {k: RB.drift_report(new["legs"][k], old["legs"][k]) for k in ("WB", "WS", "LB", "LS")}
    (OUT / "drift.json").write_text(json.dumps(rep, indent=2) + "\n")
    win = (cfg["sample"]["eval_start"], str(old["factors"].index[-1].to_period("M")))  # releases end at a month-end
    rows = []
    for rel, d in ((cfg["data"]["release"], new), (cfg["data"]["drift_release"], old)):
        tab = RB.headline_metrics(tier1_returns(d, cfg, schedule), MAIN, win, reps)
        rows.append(tab.assign(release=rel, window=f"{win[0]}..{win[1]}"))
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "drift_headline.parquet")
    print("drift: WML daily corr", round(rep["WML"]["corr_daily"], 4), "window", win)


def no_survivorship(cfg: dict, schedule, reps: int) -> None:
    rows = []
    for adj in (True, False):
        c = copy.deepcopy(cfg)
        c["data"]["survivorship_adjusted"] = adj
        tab = RB.headline_metrics(tier1_returns(load_study_data(c, ROOT), c, schedule), MAIN, eval_window(cfg), reps)
        rows.append(tab.assign(survivorship_adjusted=adj))
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "no_survivorship.parquet")


def target_cap(data: dict, cfg: dict, schedule, reps: int) -> None:
    s = setup(data, cfg)
    r = s["daily"]["tier1"]
    base_m = s["bases"]["tier1"]
    fc = pd.read_parquet(RES / "forecasts_tier1.parquet")["rv126"]
    rows = []
    for tgt in (0.10, 0.12, 0.15, 0.19):
        for cap in (1.0, 1.5, 2.0, None):
            c = copy.deepcopy(cfg)
            c["strategy"]["target_ann"], c["strategy"]["cap"] = tgt, cap
            W = pd.DataFrame({"bsc_rv126": R.bsc_weights(fc, tgt, cap),
                              "unmanaged": pd.Series(1.0, index=base_m.index)}).reindex(base_m.index)
            ret = PL.tier_returns("tier1", base_m, W, c, schedule, **s["kw"]["tier1"])
            tab = RB.headline_metrics(ret, ["bsc_rv126", "cowy"], eval_window(cfg), reps)
            w = ret.loc[eval_window(cfg)[0]:eval_window(cfg)[1], "bsc_rv126|w"]
            rows.append(tab.assign(target_ann=tgt, cap=np.inf if cap is None else cap, w_mean=w.mean(), w_max=w.max(),
                                   share_capped=float((w >= (cap or np.inf) - 1e-12).mean())))
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "target_cap.parquet")


def rebalance_refit(data: dict, cfg: dict, schedule, reps: int) -> None:
    s = setup(data, cfg)
    r = s["daily"]["tier1"]
    base_m = s["bases"]["tier1"]
    W = pd.read_parquet(RES / "weights_tier1.parquet")
    rows = []
    q = W.drop(columns="unmanaged").apply(RB.quarterly_hold).assign(unmanaged=W["unmanaged"])
    for label, WW in (("monthly", W), ("quarterly", q)):
        ret = PL.tier_returns("tier1", base_m, WW, cfg, schedule, **s["kw"]["tier1"])
        rows.append(RB.headline_metrics(ret, MAIN + ["bsc_har"], eval_window(cfg), reps)
                    .assign(check="rebalance", variant=label))
    fcs = pd.read_parquet(RES / "forecasts_tier1.parquet")
    monthly = {"gjr": econometric.gjr_garch(refit="monthly"), "har": econometric.har(refit="monthly"),
               "shar": econometric.semivar_har(refit="monthly")}
    fm = pd.DataFrame({k: fn(r) for k, fn in monthly.items()})
    fm.to_parquet(OUT / "forecasts_monthly_refit_tier1.parquet")
    tgt, cap = cfg["strategy"]["target_ann"], cfg["strategy"]["cap"]
    for label, F in (("annual", fcs[list(monthly)]), ("monthly", fm)):
        WW = pd.DataFrame({f"bsc_{k}": R.bsc_weights(F[k], tgt, cap) for k in monthly}
                          | {"bsc_rv126": W["bsc_rv126"], "unmanaged": W["unmanaged"]}).reindex(base_m.index)
        ret = PL.tier_returns("tier1", base_m, WW, cfg, schedule, **s["kw"]["tier1"])
        rows.append(RB.headline_metrics(ret, [f"bsc_{k}" for k in monthly], eval_window(cfg), reps)
                    .assign(check="refit", variant=label))
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "rebalance_refit.parquet")


def costs_turnover(data: dict, cfg: dict, schedule, reps: int) -> None:
    s = setup(data, cfg)
    rows = []
    for tier in PL.TIERS:
        base_m = s["bases"][tier]
        W = pd.read_parquet(RES / f"weights_{tier}.parquet")
        for scen in ("low", "mid", "high"):
            for tau in cfg["costs"]["turnover_grid"]:
                ret = PL.tier_returns(tier, base_m, W, cfg, schedule, scenario=scen, base_turnover=tau,
                                      **s["kw"][tier])
                tab = RB.headline_metrics(ret, MAIN, eval_window(cfg), reps)
                win = ret.loc[eval_window(cfg)[0]:eval_window(cfg)[1]]
                tab["breakeven"] = [P.breakeven_cost(win[f"{k}|gross"], win["unmanaged|gross"], win[f"{k}|traded"],
                                                     win["unmanaged|traded"]) if k != "cowy" else np.nan for k in MAIN]
                rows.append(tab.assign(tier=tier, scenario=scen, turnover=tau))
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "costs_turnover.parquet")


def subperiods(cfg: dict, reps: int) -> None:
    rows = []
    for tier in PL.TIERS:
        ret = pd.read_parquet(RES / f"returns_{tier}.parquet")
        for label, win, strats in (("1994-2003", ("1994-01", "2003-12"), ["bsc_rv126"]),
                                   ("2004-2014", ("2004-01", "2014-12"), MAIN),
                                   ("2015-2025", ("2015-01", "2025-12"), MAIN),
                                   ("2004-2025", eval_window(cfg), MAIN),
                                   ("2009-2025, the stock tiers' window", ("2009-01", "2025-12"), ["bsc_rv126"])):
            if ret.loc[win[0]:win[1], "unmanaged|net"].dropna().shape[0] < 60:
                continue
            ok = [k for k in strats if ret.loc[win[0]:win[1], f"{k}|net"].dropna().shape[0] >= 60]
            rows.append(RB.headline_metrics(ret, ok, win, reps).assign(tier=tier, period=label))
    # Stock-level tiers: the two halves of their evaluation window, and the window without the 2009 rebound.
    stock_periods = (("2004-2008, before the window", ("2004-01", "2008-12")),
                     ("2009-2016", ("2009-01", "2016-12")), ("2017-2025", ("2017-01", "2025-12")),
                     ("2010-2025, without 2009", ("2010-01", "2025-12")), ("2009-2025", stock_window(cfg)),
                     ("2004-2025, burn-in years included", ("2004-01", "2025-12")))
    for tier in PL.STOCK_TIERS:
        path = RES / f"returns_{tier}.parquet"
        if not path.exists():
            continue
        ret = pd.read_parquet(path)
        for label, win in stock_periods:
            n_unm = ret.loc[win[0]:win[1], "unmanaged|net"].dropna().shape[0]
            # a rule enters a period only if it has a return in every month of it (COWY starts in 2009)
            ok = [k for k in ("bsc_rv126", "cowy") if f"{k}|net" in ret
                  and ret.loc[win[0]:win[1], f"{k}|net"].dropna().shape[0] >= max(60, n_unm)]
            rows.append(RB.headline_metrics(ret, ok, win, reps).assign(tier=tier, period=label))
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "subperiods.parquet")


def momentum_index(data: dict, cfg: dict, reps: int) -> None:
    tri = data.get("momentum30_tri")
    if tri is None:
        print("momentum index: Nifty200 Momentum 30 TRI not present, skipped")
        return
    f = data["factors"]
    s = setup(data, cfg)
    ex = (index_returns(tri) - f.RF.reindex(index_returns(tri).index)).dropna()
    idx_m = PL.monthly_base(ex)
    wb_m = s["bases"]["tier3_long"]
    nifty_m = PL.monthly_base(PL.hedge_market(data))
    both = pd.concat({"index": idx_m, "winners_leg": wb_m, "nifty50": nifty_m}, axis=1)
    rep = {}
    for label, win in (("live_2020-09_2025-12", ("2020-09", "2025-12")), ("2005-05_2025-12", ("2005-05", "2025-12"))):
        b = both.loc[win[0]:win[1]].dropna()
        sr = (b.mean() / b.std() * np.sqrt(12)).to_dict()
        beta = float(np.cov(b["index"], b["nifty50"])[0, 1] / b["nifty50"].var())
        rep[label] = {"corr_index_winners": float(b["index"].corr(b["winners_leg"])), "sharpe": sr,
                      "mean_ann": (b.mean() * 12).to_dict(), "vol_ann": (b.std() * np.sqrt(12)).to_dict(),
                      "beta_index_on_nifty50": beta, "n": int(len(b))}
    (OUT / "momentum_index.json").write_text(json.dumps(rep, indent=2) + "\n")
    both.to_parquet(OUT / "momentum_index.parquet")
    rows = []
    for scen in ("low", "mid", "high"):
        cost = cfg["costs"]["cost_scenarios"]["tier3"][scen]
        m = RB.index_vol_managed(ex, cfg["strategy"]["target_ann"], cfg["strategy"]["cap"], cost,
                                 cfg["strategy"]["rf_spread_ann"])
        ret = m.rename(columns=lambda c: c.replace("index|", "unmanaged|"))
        for label, win in (("live_2020-09_2025-12", ("2020-09", "2025-12")), ("2006-01_2025-12", ("2006-01", "2025-12"))):
            rows.append(RB.headline_metrics(ret, ["managed"], win, reps).assign(scenario=scen, one_way_cost=cost,
                                                                               period=label))
        if scen == "mid":
            m.to_parquet(OUT / "index_managed_returns.parquet")
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "index_managed.parquet")
    print(json.dumps(rep, indent=2))


def stock_window(cfg: dict) -> tuple[str, str]:
    return cfg["sample"]["eval_start_stock"], cfg["sample"]["eval_end"]


def _from(cfg: dict, start: str) -> dict:
    c = copy.deepcopy(cfg)
    c["sample"]["eval_start"] = start
    return c


def stock_dm_late(cfg: dict, schedule, reps: int) -> None:
    """Real-time DM on the stock-level tiers over the years it exists (it needs about eight years of the tier's own
    history, so it is not part of their 2009-2025 comparison)."""
    st = load_stock_tiers(DERIVED / "stock_tiers")
    rows = []
    for tier in PL.STOCK_TIERS:
        W = pd.read_parquet(RES / f"weights_{tier}.parquet")[["unmanaged", "bsc_rv126", "dm_rt"]]
        first = W["dm_rt"].first_valid_index()
        start = str((first + pd.offsets.YearBegin(0)).to_period("M")) if first.month != 1 else str(first.to_period("M"))
        ret = PL.tier_returns(tier, st["monthly"][tier], W, _from(cfg, start), schedule,
                              hedge_beta=st["beta"] if tier == "FH" else None, holdings=st["holdings"][tier])
        tab = RB.headline_metrics(ret, ["dm_rt", "bsc_rv126"], (start, cfg["sample"]["eval_end"]), reps)
        tab["w_mean"] = [float(ret.loc[start:cfg["sample"]["eval_end"], f"{s}|w"].mean()) for s in tab.index]
        rows.append(tab.assign(tier=tier, window=f"{start}..{cfg['sample']['eval_end']}"))
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "stock_dm_late.parquet")


MIN_MEASURED = 5  # sampled stocks with a one-minute spread estimate for a month's measured cost to be used


def stock_cost_stress(cfg: dict, schedule, reps: int) -> None:
    """Tier F with the one-way cost set each month to the statutory futures charges plus the median half-spread of
    the stocks it trades, measured in the trading month on the near-month futures with the Corwin-Schultz or the
    Abdi-Ranaldo high-low estimator; and, when stage 09c has run, measured from one-minute futures bars in the
    settlement window on the formation day (and on the roll day for the roll), from 2011, with the scenario cost in
    months without a measurement."""
    st = load_stock_tiers(DERIVED / "stock_tiers")
    w_f = st["holdings"]["F"]["weights"]
    sp_cs = pd.read_parquet(RES / "nse" / "spreads_monthly.parquet")["futures_near"].dropna()
    fut = pd.read_parquet(DERIVED / "nse_stock_futures.parquet")
    near = fut[fut["expiry"] > fut["date"]]
    near = near[near["expiry"] == near.groupby(["symbol", "date"])["expiry"].transform("min")]
    sp_ar = spreads.monthly_abdi_ranaldo(near, by=["symbol", "expiry"])
    sp_cs_a = spreads.monthly(near, by=["symbol", "expiry"], clip_two_day=False)
    sp_ar_a = spreads.monthly_abdi_ranaldo(near, by=["symbol", "expiry"], clip_two_day=False)

    def cost_from(sp):
        half = spreads.leg_half_spreads(w_f, sp)
        stat = pd.Series([C.statutory_one_way(schedule, m - pd.offsets.MonthEnd(1), "equity_futures")
                          if schedule is not None else 0.0 for m in half.index], index=half.index)
        return (stat + half).reindex(st["monthly"].index)
    W = pd.read_parquet(RES / "weights_F.parquet")[["unmanaged", "bsc_rv126"]]
    win = stock_window(cfg)
    variants = [("scenario mid", None, None), ("statutory + CS half-spread", cost_from(sp_cs), None),
                ("statutory + AR half-spread", cost_from(sp_ar), None),
                ("statutory + CS averaged half-spread", cost_from(sp_cs_a), None),
                ("statutory + AR averaged half-spread", cost_from(sp_ar_a), None)]
    extra: dict = {}
    measured = RES / "nse" / "futures_intraday_monthly.parquet"
    if measured.exists():  # one-minute futures bars in the settlement window (stage 09c), from 2011
        idx = st["monthly"].index
        stat = pd.Series([C.statutory_one_way(schedule, t - pd.offsets.MonthEnd(1), "equity_futures")
                          if schedule is not None else 0.0 for t in idx], index=idx)
        scen = cfg["costs"]["scenario"]
        m = pd.read_parquet(measured)
        cost = C.with_measured_spread(stat, m.loc[m["n"] >= MIN_MEASURED, "median_half"],
                                      PL._cost("F", scen, idx, cfg, schedule))
        roll = None
        rpath = RES / "nse" / "futures_intraday_roll_monthly.parquet"
        if rpath.exists():  # roll days: average of the near and next contracts' half-spreads
            r = pd.read_parquet(rpath)
            roll = C.with_measured_spread(stat, r.loc[r["n"] >= MIN_MEASURED, "median_half"],
                                          PL._roll(scen, idx, cfg, schedule))
        variants.append(("statutory + intraday futures half-spread", cost, roll))
        qpath = RES / "nse" / "quote_check.json"
        if qpath.exists():  # the one-minute estimate set against quoted spreads on the day of the quote check
            ratio = float(json.loads(qpath.read_text())["futures"]["median_ratio_minute_bar_to_quoted"])
            scaled = C.with_measured_spread(stat, m.loc[m["n"] >= MIN_MEASURED, "median_half"] / ratio,
                                            PL._cost("F", scen, idx, cfg, schedule))
            sroll = None
            if roll is not None:
                sroll = C.with_measured_spread(stat, r.loc[r["n"] >= MIN_MEASURED, "median_half"] / ratio,
                                               PL._roll(scen, idx, cfg, schedule))
            variants.append(("statutory + intraday futures half-spread, scaled to quotes", scaled, sroll))
            extra["statutory + intraday futures half-spread, scaled to quotes"] = {"quote_ratio": ratio}
    rows = []
    for label, c, roll in variants:
        ret = PL.tier_returns("F", st["monthly"]["F"], W, _from(cfg, win[0]), schedule,
                              holdings=st["holdings"]["F"], cost=c, roll=roll)
        tab = RB.headline_metrics(ret, ["bsc_rv126", "cowy"], win, reps)
        w_ = ret.loc[win[0]:win[1]]
        tab["breakeven"] = [P.breakeven_cost(w_["bsc_rv126|gross"], w_["unmanaged|gross"], w_["bsc_rv126|traded"],
                                             w_["unmanaged|traded"]), np.nan]
        rows.append(tab.assign(costs=label, median_one_way=float(c.loc[win[0]:win[1]].median())
                               if c is not None else np.nan, **extra.get(label, {})))
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "stock_cost_stress.parquet")


def stock_value_weighted(data: dict, cfg: dict, schedule, reps: int) -> None:
    """Tier F with legs weighted by traded value in the formation month instead of equally."""
    sc = cfg["stock_tiers"]
    fac = pd.read_parquet(DERIVED / "price_factors.parquet")
    fs = pd.Series(fac["factor"].to_numpy(), index=pd.MultiIndex.from_frame(fac[["symbol", "date"]]))
    t = FT.build(pd.read_parquet(DERIVED / "nse_cash_eq.parquet"), pd.read_parquet(DERIVED / "nse_stock_futures.parquet"),
                 fs, pd.read_parquet(DERIVED / "nse_ban.parquet"), data["factors"].RF, PL.hedge_market(data),
                 sc["start"], sc["end"], sc["leg_fraction"], sc["min_signal_months"], weighting="value")
    win = stock_window(cfg)
    r, base = t["daily"]["F"].dropna(), t["monthly"]["F"]
    W = light_weights(r, base, data["factors"].MF + data["factors"].RF, cfg, dm=False)
    ret = PL.tier_returns("F", base, W, _from(cfg, win[0]), schedule, holdings=t["holdings"]["F"])
    ew = pd.read_parquet(RES / "returns_F.parquet")
    rows = [RB.headline_metrics(ret, ["bsc_rv126", "cowy"], win, reps).assign(weighting="traded value"),
            RB.headline_metrics(ew, ["bsc_rv126", "cowy"], win, reps).assign(weighting="equal")]
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "stock_value_weighted.parquet")


def stock_construction(data: dict, cfg: dict, schedule, reps: int, fractions=(0.2, 0.4)) -> None:
    """Tier F with winner and loser legs of other sizes (top and bottom 20% or 40% instead of 30%)."""
    sc = cfg["stock_tiers"]
    fac = pd.read_parquet(DERIVED / "price_factors.parquet")
    fs = pd.Series(fac["factor"].to_numpy(), index=pd.MultiIndex.from_frame(fac[["symbol", "date"]]))
    cash, fut = pd.read_parquet(DERIVED / "nse_cash_eq.parquet"), pd.read_parquet(DERIVED / "nse_stock_futures.parquet")
    ban = pd.read_parquet(DERIVED / "nse_ban.parquet")
    win = stock_window(cfg)
    rows = []
    for frac in fractions:
        t = FT.build(cash, fut, fs, ban, data["factors"].RF, PL.hedge_market(data), sc["start"], sc["end"], frac,
                     sc["min_signal_months"])
        r, base = t["daily"]["F"].dropna(), t["monthly"]["F"]
        W = light_weights(r, base, data["factors"].MF + data["factors"].RF, cfg, dm=False)
        ret = PL.tier_returns("F", base, W, _from(cfg, win[0]), schedule, holdings=t["holdings"]["F"])
        rows.append(RB.headline_metrics(ret, ["bsc_rv126"], win, reps).assign(leg_fraction=frac))
        print("legs", frac, "done", flush=True)
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "stock_construction.parquet")


def stock_raw_zero_return(data: dict, cfg: dict, schedule, reps: int) -> None:
    """Tier F rebuilt with the raw price move kept on every demerger and rights ex-date (the zero-return factors
    dropped), so signals, legs, variance forecasts and exposures all change."""
    sc = cfg["stock_tiers"]
    fac = pd.read_parquet(DERIVED / "price_factors.parquet")
    fac = fac[fac["source"] != "zero_return"]
    fs = pd.Series(fac["factor"].to_numpy(), index=pd.MultiIndex.from_frame(fac[["symbol", "date"]]))
    t = FT.build(pd.read_parquet(DERIVED / "nse_cash_eq.parquet"), pd.read_parquet(DERIVED / "nse_stock_futures.parquet"),
                 fs, pd.read_parquet(DERIVED / "nse_ban.parquet"), data["factors"].RF, PL.hedge_market(data),
                 sc["start"], sc["end"], sc["leg_fraction"], sc["min_signal_months"])
    win = stock_window(cfg)
    r, base = t["daily"]["F"].dropna(), t["monthly"]["F"]
    W = light_weights(r, base, data["factors"].MF + data["factors"].RF, cfg, dm=False)
    ret = PL.tier_returns("F", base, W, _from(cfg, win[0]), schedule, holdings=t["holdings"]["F"])
    tab = RB.headline_metrics(ret, ["bsc_rv126"], win, reps)
    tab.assign(variant="raw prices").rename_axis("strategy").reset_index().to_parquet(OUT / "stock_raw_zero_return.parquet")


def stock_ban_roll(data: dict, cfg: dict, schedule, reps: int) -> None:
    """Tier F rebuilt so that a held stock in the derivatives ban period on the roll day is closed at the roll and
    held in cash for the rest of the month (the exchange allows no new position in the next contract during a ban);
    also how often a held stock is in the ban period on the roll day."""
    sc = cfg["stock_tiers"]
    fac = pd.read_parquet(DERIVED / "price_factors.parquet")
    fs = pd.Series(fac["factor"].to_numpy(), index=pd.MultiIndex.from_frame(fac[["symbol", "date"]]))
    t = FT.build(pd.read_parquet(DERIVED / "nse_cash_eq.parquet"), pd.read_parquet(DERIVED / "nse_stock_futures.parquet"),
                 fs, pd.read_parquet(DERIVED / "nse_ban.parquet"), data["factors"].RF, PL.hedge_market(data),
                 sc["start"], sc["end"], sc["leg_fraction"], sc["min_signal_months"], ban_on_roll=True)
    win = stock_window(cfg)
    r, base = t["daily"]["F"].dropna(), t["monthly"]["F"]
    W = light_weights(r, base, data["factors"].MF + data["factors"].RF, cfg, dm=False)
    ret = PL.tier_returns("F", base, W, _from(cfg, win[0]), schedule, holdings=t["holdings"]["F"])
    c = t["counts"].loc[win[0]:win[1]]
    held = (c["winners"] + c["losers"]).sum()
    tab = RB.headline_metrics(ret, ["bsc_rv126"], win, reps)
    tab.assign(variant="ban on the roll day", closed=int(c["held_banned_on_roll_day"].sum()), held=int(held),
               months_with_closure=int((c["held_banned_on_roll_day"] > 0).sum()))         .rename_axis("strategy").reset_index().to_parquet(OUT / "stock_ban_roll.parquet")


def stock_cash_dividends(data: dict, cfg: dict, schedule, reps: int) -> None:
    """Tiers FL and FH rebuilt with dividends from NSE's corporate-action records added to the cash returns on their
    ex-dates; each with the headline rule, with borrowing for exposure above one at six points over the cash rate
    instead of one, and with exposure capped at 1 (no borrowing). Also the winners' average dividend yield."""
    from vmm.data import corpactions as CA

    sc = cfg["stock_tiers"]
    fac = pd.read_parquet(DERIVED / "price_factors.parquet")
    fs = pd.Series(fac["factor"].to_numpy(), index=pd.MultiIndex.from_frame(fac[["symbol", "date"]]))
    cash = pd.read_parquet(DERIVED / "nse_cash_eq.parquet")
    paths = sorted((ROOT / "data" / "raw" / "nse" / "ref").glob("corporate_actions_*.json"))
    y = CA.dividend_yields(cash, CA.load_dividends(paths))
    t = FT.build(cash, pd.read_parquet(DERIVED / "nse_stock_futures.parquet"), fs,
                 pd.read_parquet(DERIVED / "nse_ban.parquet"), data["factors"].RF, PL.hedge_market(data),
                 sc["start"], sc["end"], sc["leg_fraction"], sc["min_signal_months"], dividend_yields=y)
    win = stock_window(cfg)
    old = load_stock_tiers(DERIVED / "stock_tiers")["monthly"]["FL"].loc[win[0]:win[1]]
    rows = []
    for tier in ("FL", "FH"):
        r, base = t["daily"][tier].dropna(), t["monthly"][tier]
        W = light_weights(r, base, data["factors"].MF + data["factors"].RF, cfg, dm=False)
        beta = t["beta"] if tier == "FH" else None
        for label, cap, spread in (("dividends", None, None), ("dividends, borrowing at cash + 6%", None, 0.06),
                                   ("dividends, exposure capped at 1", 1.0, None)):
            c = copy.deepcopy(cfg)
            if spread is not None:
                c["strategy"]["rf_spread_ann"] = spread
            Wc = W if cap is None else W.assign(bsc_rv126=W["bsc_rv126"].clip(upper=cap))
            ret = PL.tier_returns(tier, base, Wc, _from(c, win[0]), schedule, hedge_beta=beta,
                                  holdings=t["holdings"][tier])
            rows.append(RB.headline_metrics(ret, ["bsc_rv126"], win, reps).assign(tier=tier, variant=label))
    gap = 12 * (t["monthly"]["FL"].loc[win[0]:win[1]] - old).mean()
    out = pd.concat(rows).rename_axis("strategy").reset_index()
    out.assign(dividend_gain_ann=float(gap)).to_parquet(OUT / "stock_cash_dividends.parquet")


# SEBI's minimum value of an equity derivative contract at its introduction: Rs 2 lakh (circular of 23 February
# 2004) and Rs 5 lakh, with lot sizes set so that contracts are worth Rs 5-10 lakh, from 30 October 2015 (circular
# CIR/MRD/DP/14/2015 of 13 July 2015). Later revisions are not applied here, so the result is a lower bound.
CONTRACT_FLOORS = {"2004-02-23": 2e5, "2015-10-30": 5e5}


def stock_minimum_capital(cfg: dict) -> None:
    """Smallest capital at which tier F holds at least one futures contract of every stock in its legs, at the
    exposure of the headline rule and of the unmanaged book, by period of SEBI's minimum contract value."""
    st = load_stock_tiers(DERIVED / "stock_tiers")
    W = pd.read_parquet(RES / "weights_F.parquet")
    win = stock_window(cfg)
    counts = st["counts"].loc[win[0]:win[1]]
    out = {}
    for s in ("bsc_rv126", "unmanaged"):
        c = RB.minimum_capital(counts, W[s].reindex(counts.index), CONTRACT_FLOORS) / 1e7  # rupees crore
        out[s] = {label: {"median_crore": float(c.loc[a:b].median()), "p90_crore": float(c.loc[a:b].quantile(0.9)),
                          "max_crore": float(c.loc[a:b].max()), "months": int(c.loc[a:b].notna().sum())}
                  for label, (a, b) in (("2009-01 to 2015-10", ("2009-01", "2015-10")),
                                        ("2015-11 to 2025-12", ("2015-11", "2025-12")))}
    out["floors"] = CONTRACT_FLOORS
    (OUT / "stock_minimum_capital.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


def stock_cap1(cfg: dict, schedule, reps: int) -> None:
    """Tier F with the headline rule capped at an exposure of 1, so the gross futures position never exceeds twice
    the capital and margin stays within capital for margin rates up to 50%."""
    st = load_stock_tiers(DERIVED / "stock_tiers")
    W = pd.read_parquet(RES / "weights_F.parquet")[["unmanaged", "bsc_rv126"]]
    W = W.assign(bsc_rv126=W["bsc_rv126"].clip(upper=1.0))
    win = stock_window(cfg)
    ret = PL.tier_returns("F", st["monthly"]["F"], W, _from(cfg, win[0]), schedule, holdings=st["holdings"]["F"])
    tab = RB.headline_metrics(ret, ["bsc_rv126"], win, reps)
    tab.assign(cap=1.0).rename_axis("strategy").reset_index().to_parquet(OUT / "stock_cap1.parquet")


def stock_margin(data: dict, cfg: dict, reps: int, margin: float = 0.25) -> None:
    """Tier F when margin equal to `margin` times the gross futures position (long plus short, so twice the
    exposure) sits in cash that earns nothing: each month's return loses the cash rate on that amount."""
    ret = pd.read_parquet(RES / "returns_F.parquet")
    rf = to_monthly(data["factors"].RF).reindex(ret.index)
    adj = ret.copy()
    for s in ("unmanaged", "bsc_rv126", "cowy"):
        adj[f"{s}|net"] = ret[f"{s}|net"] - margin * 2.0 * ret[f"{s}|w"].abs() * rf
    tab = RB.headline_metrics(adj, ["bsc_rv126", "cowy"], stock_window(cfg), reps)
    tab.assign(margin=margin).rename_axis("strategy").reset_index().to_parquet(OUT / "stock_margin.parquet")


def first_run(data: dict, cfg: dict, schedule, reps: int) -> None:
    """Tier 1 with the construction of the first run: monthly returns compounded from the published daily
    long-short factor, which rebalances its two sides every day, and no costs for resetting drifted legs."""
    c = copy.deepcopy(cfg)
    c["monthly_returns"] = "daily_rebalanced"
    tab = RB.headline_metrics(tier1_returns(data, c, schedule), MAIN, eval_window(cfg), reps)
    tab.assign(construction="daily rebalanced").rename_axis("strategy").reset_index().to_parquet(OUT / "first_run.parquet")


def singh_benchmark(data: dict, cfg: dict, schedule, reps: int) -> None:
    """The market-state rule of Singh et al. (2022) on tier 1 (IIMA portfolios) and tier F (stock futures), after
    costs, against the unmanaged series and BSC scaling over each tier's evaluation window."""
    f = data["factors"]
    mkt_m = PL.monthly_base(f.MF + f.RF)
    rf_m = to_monthly(f.RF)
    scen = cfg["costs"]["scenario"]
    lg = PL.leg_returns_monthly(data)
    st = load_stock_tiers(DERIVED / "stock_tiers")
    a, Rr = st["holdings"]["F"]["weights"], st["holdings"]["F"]["returns"].reindex_like(st["holdings"]["F"]["weights"])
    legs = {"tier1": (0.5 * (lg["WS"] + lg["WB"]), 0.5 * (lg["LS"] + lg["LB"]), rf_m, eval_window(cfg)),
            "F": ((a.clip(lower=0) * Rr).sum(axis=1), (-a.clip(upper=0) * Rr).sum(axis=1),
                  pd.Series(0.0, index=a.index), stock_window(cfg))}  # futures legs are already excess returns
    rows, states = [], {}
    for compare in ("per_month", "cumulative"):
        state = B.market_state(mkt_m, compare)
        for tier, (Wl, Ll, rf, win) in legs.items():
            sw = B.leg_switching(Wl, Ll, rf, state)
            base = pd.read_parquet(RES / f"returns_{tier}.parquet")
            if tier == "F":  # per-leg one-way turnover measured on the unmanaged book (net of its monthly roll)
                tau = float(((base["unmanaged|traded"] - 4.0) / 4.0).loc[win[0]:win[1]].mean())
                roll = PL._roll(scen, sw.index, cfg, schedule) * 2.0 * sw["legs"]
            else:
                tau = cfg["costs"]["base_turnover"]
                roll = 0.0
            cost = PL._cost(tier, scen, sw.index, cfg, schedule)
            net = sw["gross"] - cost * (2.0 * tau * sw["legs"] + sw["switch"]) - roll
            ret = base.assign(**{"singh|gross": sw["gross"], "singh|net": net})
            rows.append(RB.headline_metrics(ret, ["singh", "bsc_rv126"], win, reps)
                        .assign(tier=tier, comparison=compare))
            s_ = sw["state"].loc[win[0]:win[1]]
            states[f"{tier}_{compare}"] = {k: int(v) for k, v in s_.value_counts().items()}
    pd.concat(rows).rename_axis("strategy").reset_index().to_parquet(OUT / "singh.parquet")
    (OUT / "singh_states.json").write_text(json.dumps(states, indent=2) + "\n")


def main(reps: int = 10000, only: set | None = None) -> None:
    """Run every robustness step, or only those named in `only` (python scripts/10_robustness.py [reps]
    [--only "sub-periods,Singh et al. benchmark"])."""
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "default.yaml")
    sp = ROOT / "configs" / "cost_schedule.csv"
    schedule = C.cost_schedule(sp) if sp.exists() else None
    data = load_study_data(cfg, ROOT)
    steps = [("momentum index", lambda: momentum_index(data, cfg, reps)),
             ("sub-periods", lambda: subperiods(cfg, reps)),
             ("costs x turnover", lambda: costs_turnover(data, cfg, schedule, reps)),
             ("targets and caps", lambda: target_cap(data, cfg, schedule, reps)),
             ("release drift", lambda: drift(cfg, schedule, reps)),
             ("survivorship", lambda: no_survivorship(cfg, schedule, reps)),
             ("rebalancing and refits", lambda: rebalance_refit(data, cfg, schedule, reps)),
             ("Singh et al. benchmark", lambda: singh_benchmark(data, cfg, schedule, reps)),
             ("stock tiers: DM over its own years", lambda: stock_dm_late(cfg, schedule, reps)),
             ("stock tiers: spread stress", lambda: stock_cost_stress(cfg, schedule, reps)),
             ("stock tiers: value weights", lambda: stock_value_weighted(data, cfg, schedule, reps)),
             ("stock tiers: margin", lambda: stock_margin(data, cfg, reps)),
             ("stock tiers: leg sizes", lambda: stock_construction(data, cfg, schedule, reps)),
             ("stock tiers: exposure cap 1", lambda: stock_cap1(cfg, schedule, reps)),
             ("stock tiers: raw prices on zero-return days", lambda: stock_raw_zero_return(data, cfg, schedule, reps)),
             ("stock tiers: ban on the roll day", lambda: stock_ban_roll(data, cfg, schedule, reps)),
             ("stock tiers: cash tiers with dividends", lambda: stock_cash_dividends(data, cfg, schedule, reps)),
             ("stock tiers: minimum capital", lambda: stock_minimum_capital(cfg)),
             ("first-run construction", lambda: first_run(data, cfg, schedule, reps))]
    for name, fn in steps:
        if only and name not in only:
            continue
        t0 = time.time()
        fn()
        print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None
    nums = [a for a in args if a.isdigit()]
    main(int(nums[0]) if nums else 10000, only)
