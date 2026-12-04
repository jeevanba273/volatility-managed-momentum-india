"""End-to-end study: forecasts -> weights -> gross and net returns -> evaluation, per tradability tier.

The 16-strategy family and the headline specification are fixed here, before any out-of-sample result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vmm import costs as C
from vmm import portfolio as P
from vmm import recipes as R
from vmm.data.iima import to_monthly
from vmm.evaluate import forecast as FE
from vmm.evaluate import perf as PF
from vmm.evaluate import tests as T
from vmm.forecasters import econometric, ml, simple
from vmm.tiers import rolling_beta, tier_daily, tier_monthly
from vmm.variance import realised_variance_monthly

FORECASTERS = ["rv21", "rv63", "rv126", "ewma1", "ewma3", "ewma6", "gjr", "har", "shar", "lgbm", "chronos2"]
FAMILY = [f"bsc_{k}" for k in FORECASTERS] + ["mm_rt", "wang_yan", "semivol", "dm_rt", "cowy"]
UPPER_BOUNDS = ["mm_full", "dm_full"]
HEADLINE = {"tier": "tier1", "strategy": "bsc_rv126", "target_ann": 0.12, "cap": 2.0, "returns": "net",
            "scenario": "mid"}
TIERS = ("tier1", "tier2", "tier3_long", "tier3_hedged")
STOCK_TIERS = ("F", "FL", "FH")  # built from NSE stock and futures files (vmm.futures_tier)
LONG_ONLY = {"tier3_long", "tier3_hedged", "FL", "FH"}
COWY_WEIGHT_CAP = 5.0  # sum of absolute weights on the two portfolios (Cederburg et al. 2020)


def monthly_base(daily: pd.Series) -> pd.Series:
    """Compounded monthly return; a month with any missing trading day is missing."""
    per = daily.index.to_period("M")
    missing = daily.isna().groupby(per).any()
    m = (1.0 + daily.fillna(0.0)).groupby(per).prod() - 1.0
    m[missing.to_numpy()] = np.nan
    m.index = m.index.to_timestamp(how="end").normalize()
    return m


def make_forecasters(market_total_daily: pd.Series, vix: pd.Series | None, names: list[str]) -> dict:
    table = {
        "rv21": lambda: simple.rolling_rv(21), "rv63": lambda: simple.rolling_rv(63),
        "rv126": lambda: simple.rolling_rv(126), "ewma1": lambda: simple.ewma(1), "ewma3": lambda: simple.ewma(3),
        "ewma6": lambda: simple.ewma(6), "gjr": econometric.gjr_garch, "har": econometric.har,
        "shar": econometric.semivar_har, "lgbm": lambda: ml.lgbm(market_total_daily, vix),
        "chronos2": lambda: ml.chronos2(),
    }
    return {n: table[n]() for n in names}


def run_forecasts(r_daily: pd.Series, fmap: dict) -> pd.DataFrame:
    return pd.DataFrame({n: fn(r_daily) for n, fn in fmap.items()})


def strategy_weights(r_daily: pd.Series, base_m: pd.Series, fcs: pd.DataFrame, market_total_daily: pd.Series,
                     cfg: dict) -> pd.DataFrame:
    tgt, cap = cfg["strategy"]["target_ann"], cfg["strategy"]["cap"]
    W = {f"bsc_{k}": R.bsc_weights(fcs[k], tgt, cap) for k in fcs.columns}
    W["mm_rt"] = R.mm_weights(r_daily, base_m, realtime=True, cap=cap)
    W["mm_full"] = R.mm_weights(r_daily, base_m, realtime=False, cap=cap)
    W["wang_yan"] = R.wang_yan_weights(r_daily, base_m, tgt, cap)
    W["semivol"] = R.semivol_weights(r_daily, base_m, tgt, cap)
    W["dm_rt"] = R.dm_weights(r_daily, base_m, market_total_daily, realtime=True, target_ann=tgt, cap=cap)
    W["dm_full"] = R.dm_weights(r_daily, base_m, market_total_daily, realtime=False, target_ann=tgt, cap=cap)
    W["unmanaged"] = pd.Series(1.0, index=base_m.index)
    return pd.DataFrame(W).reindex(base_m.index)


def _cost(tier: str, scenario: str, idx: pd.DatetimeIndex, cfg: dict, schedule: pd.DataFrame | None) -> pd.Series:
    scen = cfg["costs"]["cost_scenarios"]
    if schedule is None:
        return pd.Series(float(scen[C.SCENARIO_KEY[tier]][scenario]), index=idx)
    return C.cost_series(tier, scenario, idx, scen, schedule, cfg["costs"].get("combine", "max"))


def _roll(scenario: str, idx: pd.DatetimeIndex, cfg: dict, schedule: pd.DataFrame | None) -> pd.Series:
    rc = cfg["costs"].get("roll_cost")
    return pd.Series(0.0, index=idx) if rc is None else C.roll_series(scenario, idx, rc, schedule)


def cowy_min_train(both_available: pd.Series, eval_start: str, cap: int = 120, floor: int = 60) -> int:
    """Training months for the combination: all months before the evaluation start, at most 120 (Cederburg et
    al. 2020), so that the combination exists from the first evaluation month."""
    n = int(both_available.dropna().loc[: pd.Timestamp(eval_start) - pd.offsets.MonthEnd(1)].shape[0])
    if n < floor:
        raise ValueError(f"only {n} months before {eval_start}; at least {floor} needed")
    return min(cap, n)


def tier_returns(tier: str, base_m: pd.Series, W: pd.DataFrame, cfg: dict, schedule: pd.DataFrame | None,
                 hedge_beta: pd.Series | None = None, scenario: str | None = None,
                 base_turnover: float | None = None, leg_returns: pd.DataFrame | None = None,
                 leg_weights: dict | None = None, holdings: dict | None = None,
                 cost: pd.Series | None = None, roll: pd.Series | None = None) -> pd.DataFrame:
    """Columns '<strategy>|gross', '|net', '|w', '|traded' for every weight column, plus the combination.
    Stock-level tiers pass their `holdings`, from which trades are measured exactly. `cost` replaces the scenario's
    one-way cost by a monthly series (for stress tests), and `roll` the cost per unit of futures rolled."""
    scenario = scenario or cfg["costs"]["scenario"]
    tau = cfg["costs"]["base_turnover"] if base_turnover is None else base_turnover
    spread, hcost = cfg["strategy"]["rf_spread_ann"], cfg["costs"]["hedge_cost"]
    cols = {}
    cost_all = (_cost(tier, scenario, base_m.index, cfg, schedule) if cost is None  # depends on the month only
                else cost.reindex(base_m.index))
    roll_all = _roll(scenario, base_m.index, cfg, schedule) if roll is None else roll.reindex(base_m.index)

    def add(s: str, w: pd.Series) -> None:
        w = w.where(base_m.notna()).dropna()
        if tier in LONG_ONLY:
            w = w.clip(lower=0.0)  # a long-only investor cannot short the winners
        g = P.managed_gross(base_m.reindex(w.index), w, spread)
        tv = P.traded_value(w, tier, tau, hedge_beta, leg_returns, leg_weights, holdings)
        net = P.managed_net(g, tv, cost_all.reindex(w.index), hcost, roll_all.reindex(w.index))
        cols[f"{s}|gross"], cols[f"{s}|net"], cols[f"{s}|w"] = g, net, w
        cols[f"{s}|traded"] = tv["main"] + tv["hedge"] + tv["roll"]

    for s in W.columns:
        add(s, W[s])
    out = pd.DataFrame(cols)
    # Cederburg et al. combination: weights chosen from past net returns, then held as one net exposure to the
    # factor, e = x_f + x_m * w, which is costed, financed and capped like every other rule.
    # A tier with too short a history before the evaluation starts gets no combination (see late_rules).
    both = (out["unmanaged|net"] + out["bsc_rv126|net"]).dropna()
    cap = cfg["strategy"]["cap"]
    try:
        n_train = cowy_min_train(both, cfg["sample"]["eval_start"])
    except ValueError:
        n_train = None
    if n_train is not None:
        E = R.cowy_exposures(out["unmanaged|net"], out["bsc_rv126|net"], out["bsc_rv126|w"], cfg["strategy"]["gamma"],
                             n_train, COWY_WEIGHT_CAP)
        for s in ("cowy", "cowy_uopt"):
            add(s, E[s] if cap is None else E[s].clip(-cap, cap))  # cap None: the uncapped robustness variant
    # Timing versus de-leveraging: a constant exposure, set in real time, with the headline rule's volatility.
    add("static_matched", PF.vol_matched_exposure(cols["bsc_rv126|gross"], base_m).clip(upper=cap))
    return pd.DataFrame(cols).reindex(base_m.index)


def common_months(ret: pd.DataFrame) -> pd.DataFrame:
    """Rows where every strategy has a net return, so that all strategies are compared on the same months."""
    net = [c for c in ret.columns if c.endswith("|net")]
    return ret.loc[ret[net].notna().all(axis=1)]


def _strategies(ret: pd.DataFrame) -> list[str]:
    return sorted({c.split("|")[0] for c in ret.columns if c.endswith("|net")})


def evaluate(ret: pd.DataFrame, rf_m: pd.Series, fcs: pd.DataFrame, r_daily: pd.Series, cfg: dict,
             reps: int = 10000) -> dict:
    s0, s1 = cfg["sample"]["eval_start"], cfg["sample"]["eval_end"]
    win = common_months(ret.loc[s0:s1])
    gamma, seed = cfg["strategy"]["gamma"], cfg.get("seed", 0)
    rows, tests = [], []
    for s in _strategies(win):
        placebo = (T.timing_placebo(win["unmanaged|gross"], win[f"{s}|w"])["p"]
                   if s not in ("unmanaged", "static_matched") else np.nan)
        for kind in ("gross", "net"):
            x = win[f"{s}|{kind}"].dropna()
            if len(x) < 24:
                continue
            p = PF.perf_table(x, gamma)
            p.update({"strategy": s, "kind": kind, "ce_power": PF.ce_power(x, rf_m, gamma),
                      "ce_opt_gain": PF.ce_gain_optimal(x, win[f"unmanaged|{kind}"], gamma),
                      "mean_w": float(win[f"{s}|w"].mean()) if f"{s}|w" in win else np.nan})
            rows.append(p)
            bench = "cowy_uopt" if s == "cowy" else "unmanaged"
            if s in (bench, "cowy_uopt"):
                continue
            u = win[f"{bench}|{kind}"]
            z, pd_ = T.sharpe_diff_delta(x, u)
            span = T.spanning_alpha(x, u)
            lo, hi = T.sharpe_diff_ci(x, u, reps=reps, seed=seed)
            static = (T.sharpe_diff_boot(x, win[f"static_matched|{kind}"], reps=reps, seed=seed)
                      if s != "static_matched" else np.nan)
            tests.append({"strategy": s, "kind": kind, "benchmark": bench, "sr_diff_z": z, "sr_diff_p": pd_,
                          "sr_diff_boot_p": T.sharpe_diff_boot(x, u, reps=reps, seed=seed),
                          "sr_diff_ci_lo": lo, "sr_diff_ci_hi": hi, "placebo_p": placebo, "static_boot_p": static,
                          "jk_p": T.jk_memmel(x, u)[1], **{f"span_{k}": v for k, v in span.items()}})
    perf = pd.DataFrame(rows).set_index(["strategy", "kind"])
    tst = pd.DataFrame(tests).set_index(["strategy", "kind"])
    be, be0 = {}, {}
    for s in _strategies(win):
        be0[s] = P.breakeven_zero_sharpe(win[f"{s}|gross"], win[f"{s}|traded"])
        if s in ("unmanaged", "cowy", "cowy_uopt"):
            continue
        be[s] = P.breakeven_cost(win[f"{s}|gross"], win["unmanaged|gross"], win[f"{s}|traded"], win["unmanaged|traded"])
    fam = [s for s in FAMILY if f"{s}|net" in win]
    famret = win[[f"{s}|net" for s in fam]].set_axis(fam, axis=1).dropna()
    u_net = win["unmanaged|net"].reindex(famret.index)
    diff = famret.sub(u_net, axis=0)  # managed minus unmanaged, one column per rule
    dsr_ = diff.mean() / diff.std()
    best = dsr_.idxmax()
    head = HEADLINE["strategy"]
    snooping = {
        "family": fam,
        "family_sharpe": T.sharpe_family_test(win["unmanaged|net"], famret, reps=reps, seed=seed),
        "family_sharpe_stationary": T.sharpe_family_test(win["unmanaged|net"], famret, reps=reps, seed=seed,
                                                         method="stationary"),
        "mcs": T.mcs_utility(pd.concat([famret, win["unmanaged|net"].rename("unmanaged")], axis=1),
                             gamma=gamma, reps=reps, seed=seed, standardise_to=None),
        # Deflated Sharpe ratio of the managed-minus-unmanaged return of the best rule, deflated for the family
        "dsr_difference": {"best": best, "dsr": T.deflated_sharpe(
            float(dsr_[best]), dsr_.to_numpy(), len(diff), float(diff[best].skew()), float(diff[best].kurt() + 3))},
        "block_sensitivity": {
            **{f"circular_{b}": T.sharpe_diff_boot(win[f"{head}|net"], win["unmanaged|net"], block=b, reps=reps,
                                                   seed=seed) for b in (3, 6, 12, 24)},
            "stationary_6": T.sharpe_diff_boot(win[f"{head}|net"], win["unmanaged|net"], block=6, reps=reps,
                                               seed=seed, method="stationary")},
    }
    out_ = win.loc[(win.index < "2008-01-01") | (win.index > "2009-12-31")]
    sr = lambda x: x.mean() / x.std()  # noqa: E731
    leave_out = {"sr_diff_boot_p": T.sharpe_diff_boot(out_[f"{head}|net"], out_["unmanaged|net"], reps=reps, seed=seed),
                 "sr_diff_ann": float(np.sqrt(12) * (sr(out_[f"{head}|net"]) - sr(out_["unmanaged|net"]))),
                 "months": int(len(out_))}
    rv = realised_variance_monthly(r_daily)
    acc = FE.accuracy_table(rv.loc[s0:s1], fcs.loc[s0:s1], bench="rv126", reps=reps, seed=seed)
    ce_u = perf.loc[("unmanaged", "net"), "ce_ann"]
    value = pd.DataFrame({"ce_gain": {k: perf.loc[(f"bsc_{k}", "net"), "ce_ann"] - ce_u for k in fcs.columns
                                      if (f"bsc_{k}", "net") in perf.index}})
    net_k = pd.DataFrame({k: win[f"bsc_{k}|net"] for k in fcs.columns if f"bsc_{k}|net" in win})
    link = {**FE.accuracy_value_link(acc, value),
            **FE.accuracy_value_boot(rv.loc[s0:s1], fcs.loc[s0:s1], net_k, reps=reps, seed=seed)}
    return {"perf": perf, "tests": tst, "breakeven": pd.Series(be, name="breakeven_one_way"),
            "breakeven_zero": pd.Series(be0, name="breakeven_zero_sharpe"), "snooping": snooping,
            "leave_out": leave_out, "accuracy": acc, "link": link, "returns": ret}


def hedge_market(data: dict) -> pd.Series:
    """Daily market excess return used for the long-only hedge: Nifty 50 total return minus RF where its history
    exists (the index futures actually traded, available from June 2000), spliced with the IIMA market premium
    before that, which only enters the training years."""
    f = data["factors"]
    if data.get("nifty50_tri") is None:
        return f.MF
    from vmm.data.market import index_returns
    nifty = index_returns(data["nifty50_tri"]).reindex(f.index) - f.RF
    return nifty.where(nifty.notna(), f.MF)


LEG_WEIGHTS = {"tier1": {"WS": 0.5, "WB": 0.5, "LS": 0.5, "LB": 0.5}, "tier2": {"WB": 1.0, "LB": 1.0}}


def monthly_bases(data: dict, cfg: dict) -> pd.DataFrame:
    """Monthly excess return of every tier: held for the month ("buy_and_hold", the default) or the compounded
    daily-rebalanced series ("daily_rebalanced", as the IIMA factor is published)."""
    f = data["factors"]
    hm = hedge_market(data)
    mode = cfg.get("monthly_returns", "buy_and_hold")
    if mode == "daily_rebalanced":
        daily = tier_daily(f, data["legs"], market_excess=hm)
        return pd.DataFrame({t: monthly_base(daily[t]) for t in TIERS})
    if mode != "buy_and_hold":
        raise ValueError(f"unknown monthly_returns setting {mode!r}")
    return tier_monthly(f, data["legs"], market_excess=hm)


def leg_returns_monthly(data: dict) -> pd.DataFrame:
    """Monthly buy-and-hold return of each size-momentum portfolio (for the month-end reset of drifted legs)."""
    lg = data["legs"].reindex(data["factors"].index)
    return pd.DataFrame({c: monthly_base(lg[c]) for c in ("WB", "WS", "LB", "LS")})


def iima_inputs(data: dict, cfg: dict) -> dict:
    """What the IIMA tiers need besides weights: daily series (for forecasts), monthly returns, and the keyword
    arguments of tier_returns for each tier (hedge ratio, leg returns and leg weights for the month-end reset trades
    of buy-and-hold legs). Shared by run_all and the robustness checks so both build returns the same way."""
    f = data["factors"]
    hm = hedge_market(data)
    daily = tier_daily(f, data["legs"], market_excess=hm)
    beta = rolling_beta(daily["tier3_long"], hm)
    bh = cfg.get("monthly_returns", "buy_and_hold") == "buy_and_hold"
    legs_m = leg_returns_monthly(data) if bh else None
    kw = {}
    for tier in TIERS:
        lw = LEG_WEIGHTS.get(tier) if bh else None
        kw[tier] = {"hedge_beta": beta if tier == "tier3_hedged" else None,
                    "leg_returns": legs_m if lw else None, "leg_weights": lw}
    return {"daily": daily, "bases": monthly_bases(data, cfg), "beta": beta, "kw": kw}


def _run_tier(tier: str, r: pd.Series, base_m: pd.Series, data: dict, cfg: dict, schedule, forecasters, reps,
              **kw) -> dict:
    f = data["factors"]
    mkt_total = f.MF + f.RF
    fcs = run_forecasts(r, make_forecasters(mkt_total, data.get("vix"), forecasters))
    W = strategy_weights(r, base_m, fcs, mkt_total, cfg)
    # A rule whose real-time weights do not exist yet when the evaluation starts (the tier's own history is too
    # short to fit it) is left out of this tier's comparison rather than shortening the evaluation for all rules.
    start = pd.Timestamp(cfg["sample"]["eval_start"]) + pd.offsets.MonthEnd(0)
    late = [c for c in W.columns if W[c].first_valid_index() is None or W[c].first_valid_index() > start]
    ret = tier_returns(tier, base_m, W.drop(columns=late), cfg, schedule, **kw)
    if "cowy|net" not in ret:
        late.append("cowy")  # fewer than 60 months to train the combination before the evaluation starts
    res = evaluate(ret, to_monthly(f.RF), fcs, r, cfg, reps)
    res["forecasts"], res["weights"], res["late_rules"] = fcs, W, late
    return res


def run_all(data: dict, cfg: dict, schedule: pd.DataFrame | None, forecasters: list[str] = FORECASTERS,
            tiers: tuple[str, ...] = TIERS, reps: int = 10000, stock_tiers: tuple[str, ...] = (),
            on_tier=None) -> dict:
    """Every tier's forecasts, strategies and evaluation. The stock-level tiers (`stock_tiers`, from
    data["stock_tiers"]) start in 2003 and are evaluated from cfg["sample"]["eval_start_stock"], after the
    burn-in their shorter history needs. `on_tier(tier, result)` is called as each tier finishes (to save it)."""
    inp = iima_inputs(data, cfg)
    out = {}
    for tier in tiers:
        out[tier] = _run_tier(tier, inp["daily"][tier], inp["bases"][tier], data, cfg, schedule, forecasters, reps,
                              **inp["kw"][tier])
        if on_tier:
            on_tier(tier, out[tier])
    if stock_tiers:
        st = data["stock_tiers"]
        cfg_s = {**cfg, "sample": {**cfg["sample"], "eval_start": cfg["sample"]["eval_start_stock"]}}
        for tier in stock_tiers:
            out[tier] = _run_tier(tier, st["daily"][tier].dropna(), st["monthly"][tier], data, cfg_s, schedule,
                                  forecasters, reps, hedge_beta=st["beta"] if tier == "FH" else None,
                                  holdings=st["holdings"][tier])
            if on_tier:
                on_tier(tier, out[tier])
    if HEADLINE["tier"] not in out:
        return out
    h = out[HEADLINE["tier"]]
    out["headline"] = {
        **HEADLINE,
        "sharpe_net": float(h["perf"].loc[(HEADLINE["strategy"], "net"), "sharpe"]),
        "sharpe_net_unmanaged": float(h["perf"].loc[("unmanaged", "net"), "sharpe"]),
        "sr_diff_boot_p": float(h["tests"].loc[(HEADLINE["strategy"], "net"), "sr_diff_boot_p"]),
        "ce_gain_net": float(h["perf"].loc[(HEADLINE["strategy"], "net"), "ce_ann"]
                             - h["perf"].loc[("unmanaged", "net"), "ce_ann"]),
        "mdd_net": float(h["perf"].loc[(HEADLINE["strategy"], "net"), "mdd"]),
        "mdd_net_unmanaged": float(h["perf"].loc[("unmanaged", "net"), "mdd"]),
    }
    return out
