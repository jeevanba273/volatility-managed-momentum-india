import numpy as np
import pandas as pd
import pytest

from vmm import pipeline as PL


def test_family_is_exactly_16():
    assert len(PL.FAMILY) == 16 and len(set(PL.FAMILY)) == 16
    assert "bsc_rv126" in PL.FAMILY and "dm_rt" in PL.FAMILY and "cowy" in PL.FAMILY
    assert PL.HEADLINE == {"tier": "tier1", "strategy": "bsc_rv126", "target_ann": 0.12, "cap": 2.0,
                           "returns": "net", "scenario": "mid"}


def _synthetic(years=20, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("1995-01-02", periods=252 * years)
    n = len(idx)
    mkt = rng.normal(0.0004, 0.011, n)
    vol = 0.01 * np.exp(np.convolve(rng.normal(0, 0.25, n), np.ones(25) / 25, mode="same"))
    legs = pd.DataFrame({
        "WB": mkt + rng.normal(0.0004, 1, n) * vol, "WS": mkt + rng.normal(0.0005, 1, n) * vol,
        "LB": mkt + rng.normal(-0.0002, 1, n) * vol, "LS": mkt + rng.normal(-0.0002, 1, n) * vol}, index=idx)
    wml = 0.5 * ((legs.WS - legs.LS) + (legs.WB - legs.LB))
    factors = pd.DataFrame({"SMB": 0.0, "HML": 0.0, "WML": wml, "MF": mkt, "RF": 0.00025}, index=idx)
    vix = pd.Series(np.abs(rng.normal(18, 4, n)) + 8, index=idx).loc["2005-01-01":]
    return {"factors": factors, "legs": legs, "vix": vix}


@pytest.fixture
def cfg():
    return {
        "sample": {"eval_start": "2005-01", "eval_end": "2014-12"},
        "strategy": {"target_ann": 0.12, "cap": 2.0, "gamma": 5, "rf_spread_ann": 0.01},
        "costs": {"scenario": "mid", "base_turnover": 0.18, "hedge_cost": 0.0002,
                  "cost_scenarios": {"tier1": {"low": 0.0015, "mid": 0.003, "high": 0.005},
                                     "tier2": {"low": 0.0005, "mid": 0.001, "high": 0.002},
                                     "tier3": {"low": 0.0005, "mid": 0.001, "high": 0.002}}},
        "seed": 0,
    }


def test_pipeline_end_to_end_synthetic(cfg, monkeypatch):
    from vmm.forecasters import ml
    monkeypatch.setitem(ml.LGBM_PARAMS, "n_estimators", 20)
    data = _synthetic()
    names = [f for f in PL.FORECASTERS if f != "chronos2"]
    out = PL.run_all(data, cfg, schedule=None, forecasters=names, tiers=("tier1",), reps=200)
    res = out["tier1"]
    ev = res["perf"]
    window = res["returns"].loc[cfg["sample"]["eval_start"]:cfg["sample"]["eval_end"]]
    fam = [s for s in PL.FAMILY if s != "bsc_chronos2"]
    assert window[[f"{s}|net" for s in fam] + ["unmanaged|net"]].notna().all().all()
    assert window.index[0] == pd.Timestamp("2005-01-31")
    assert {"bsc_rv126", "unmanaged", "mm_full", "dm_full"} <= set(ev.index.get_level_values("strategy"))
    assert "headline" in out and out["headline"]["strategy"] == "bsc_rv126"
    assert np.isfinite(out["headline"]["sharpe_net"])
    assert set(res["snooping"]) >= {"family_sharpe", "family_sharpe_stationary", "mcs", "dsr_difference",
                                    "block_sensitivity"}
    assert "spa" not in res["snooping"]
    assert 0 < res["snooping"]["family_sharpe"]["p_familywise"] <= 1
    assert set(res["snooping"]["family_sharpe"]["p_stepdown"]) == set(res["snooping"]["family"])
    assert set(res["snooping"]["block_sensitivity"]) == {"circular_3", "circular_6", "circular_12", "circular_24",
                                                         "stationary_6"}
    # Task 5: timing versus de-leveraging, intervals, placebo, absolute break-even, leave 2008-09 out
    assert ("static_matched", "net") in ev.index and "ce_opt_gain" in ev.columns
    t = res["tests"].loc[("bsc_rv126", "net")]
    assert t["sr_diff_ci_lo"] < t["sr_diff_ci_hi"] and 0 < t["placebo_p"] <= 1 and 0 < t["static_boot_p"] <= 1
    assert res["breakeven_zero"]["bsc_rv126"] >= 0
    assert set(res["leave_out"]) == {"sr_diff_boot_p", "sr_diff_ann", "months"}
    assert {"spearman_rho", "rho_qlike_scaled", "ci_qlike_scaled", "rho_log_corr"} <= set(res["link"])


def test_cowy_training_months_rule():
    idx = pd.date_range("1994-04-30", periods=400, freq="ME")
    both = pd.Series(1.0, index=idx)
    assert PL.cowy_min_train(both, "2004-01") == 117  # months Apr 1994 .. Dec 2003
    assert PL.cowy_min_train(both, "2020-01") == 120
    with pytest.raises(ValueError):
        PL.cowy_min_train(both, "1996-01")


def test_hedge_market_prefers_nifty_tri():
    data = _synthetic(years=3)
    f = data["factors"]
    assert PL.hedge_market(data).equals(f.MF)
    lvl = (1 + pd.Series(0.001, index=f.index[200:])).cumprod() * 100  # index history starts later
    data["nifty50_tri"] = lvl
    m = PL.hedge_market(data)
    assert m.iloc[300] == pytest.approx(0.001 - f.RF.iloc[300])  # Nifty where available
    assert m.iloc[50] == pytest.approx(f.MF.iloc[50])  # IIMA market premium before the index history
    assert m.notna().all()


def test_tier_daily_accepts_market_excess():
    data = _synthetic(years=3)
    f = data["factors"]
    mx = f.MF + pd.Series(np.random.default_rng(9).normal(0, 0.01, len(f)), index=f.index)  # a different market
    from vmm.tiers import tier_daily
    t = tier_daily(f, data["legs"], market_excess=mx)
    t2 = tier_daily(f, data["legs"])
    assert not t.tier3_hedged.equals(t2.tier3_hedged)


def test_monthly_base_drops_incomplete_months():
    idx = pd.bdate_range("2020-01-01", "2020-03-31")
    d = pd.Series(0.001, index=idx)
    d.loc["2020-02-10"] = np.nan
    m = PL.monthly_base(d)
    assert np.isnan(m.loc["2020-02-29"]) and np.isfinite(m.loc["2020-01-31"])


def test_common_months_keeps_rows_where_every_strategy_exists():
    idx = pd.date_range("2004-01-31", periods=5, freq="ME")
    ret = pd.DataFrame({"unmanaged|net": [0.01] * 5, "unmanaged|gross": [0.01] * 5,
                        "a|net": [0.01, np.nan, 0.02, 0.0, 0.01], "a|gross": [0.01] * 5,
                        "b|net": [0.01, 0.01, 0.02, np.nan, 0.01], "b|w": [1.0] * 5}, index=idx)
    out = PL.common_months(ret)
    assert list(out.index) == [idx[0], idx[2], idx[4]]  # the unmanaged series is cut to the same months


def test_headline_metrics_unmanaged_on_same_months():
    from vmm import robustness as RB
    idx = pd.date_range("2004-01-31", periods=80, freq="ME")
    rng = np.random.default_rng(5)
    u = rng.normal(0.01, 0.05, 80)
    u[10] = -0.60  # a crash month the managed strategy has no return for
    m = rng.normal(0.01, 0.03, 80)
    m[10] = np.nan
    tab = RB.headline_metrics(pd.DataFrame({"unmanaged|net": u, "x|net": m}, index=idx), ["x"], ("2004-01", "2010-12"),
                              reps=50)
    assert tab.loc["x", "mdd_unmanaged"] > -0.6  # the crash month is not part of the comparison


def test_long_only_tiers_never_short(cfg):
    idx = pd.date_range("1995-01-31", periods=200, freq="ME")
    rng = np.random.default_rng(7)
    base = pd.Series(rng.normal(0.01, 0.05, 200), index=idx)
    W = pd.DataFrame({"unmanaged": 1.0, "bsc_rv126": rng.uniform(0.4, 1.6, 200),
                      "dm_rt": np.where(np.arange(200) % 5 == 0, -0.3, 0.6)},
                     index=idx)
    for tier in ("tier3_long", "tier3_hedged", "tier1"):
        out = PL.tier_returns(tier, base, W, cfg, schedule=None, hedge_beta=pd.Series(1.0, index=idx))
        if tier == "tier1":
            assert (out["dm_rt|w"] < 0).any()  # long-short tiers may go short
        else:
            assert (out["dm_rt|w"].dropna() >= 0).all()


def test_cowy_is_costed_on_its_net_exposure(cfg):
    from vmm import portfolio as P
    idx = pd.date_range("1994-06-30", periods=260, freq="ME")
    rng = np.random.default_rng(11)
    base = pd.Series(rng.normal(0.012, 0.06, 260), index=idx)
    W = pd.DataFrame({"unmanaged": 1.0, "bsc_rv126": rng.uniform(0.3, 1.9, 260)}, index=idx)
    out = PL.tier_returns("tier1", base, W, cfg, schedule=None)
    e = out["cowy|w"].dropna()
    assert len(e) > 100 and e.abs().max() <= cfg["strategy"]["cap"] + 1e-12
    cost = cfg["costs"]["cost_scenarios"]["tier1"]["mid"]
    g = P.managed_gross(base.reindex(e.index), e, cfg["strategy"]["rf_spread_ann"])
    net = P.managed_net(g, P.traded_value(e, "tier1", cfg["costs"]["base_turnover"]), cost, cfg["costs"]["hedge_cost"])
    assert np.allclose(out.loc[e.index, "cowy|net"], net)
    assert out["cowy_uopt|w"].dropna().abs().max() <= cfg["strategy"]["cap"] + 1e-12


def test_tier2_pays_the_futures_roll(cfg):
    from vmm import portfolio as P
    cfg = {**cfg, "costs": {**cfg["costs"], "roll_cost": {"low": 0.0001, "mid": 0.0002, "high": 0.0005}}}
    idx = pd.date_range("1994-06-30", periods=200, freq="ME")
    rng = np.random.default_rng(3)
    base = pd.Series(rng.normal(0.01, 0.05, 200), index=idx)
    W = pd.DataFrame({"unmanaged": 1.0, "bsc_rv126": rng.uniform(0.3, 1.9, 200)}, index=idx)
    out = PL.tier_returns("tier2", base, W, cfg, schedule=None)
    w = out["bsc_rv126|w"]
    tv = P.traded_value(w, "tier2", cfg["costs"]["base_turnover"])
    g = P.managed_gross(base, w, cfg["strategy"]["rf_spread_ann"])
    expected = P.managed_net(g, tv, 0.001, cfg["costs"]["hedge_cost"], roll_cost=0.0002)
    assert np.allclose(out["bsc_rv126|net"], expected)


def test_monthly_bases_follow_the_setting(cfg):
    from vmm.tiers import tier_daily, tier_monthly
    data = _synthetic(years=4)
    f = data["factors"]
    bh = PL.monthly_bases(data, {**cfg, "monthly_returns": "buy_and_hold"})
    dr = PL.monthly_bases(data, {**cfg, "monthly_returns": "daily_rebalanced"})
    daily = tier_daily(f, data["legs"], market_excess=PL.hedge_market(data))
    assert np.allclose(dr["tier1"].dropna(), PL.monthly_base(daily["tier1"]).dropna())
    m = tier_monthly(f, data["legs"], market_excess=PL.hedge_market(data))
    assert np.allclose(bh["tier2"].dropna(), m["tier2"].dropna())
    assert not np.allclose(bh["tier1"].dropna(), dr["tier1"].dropna())



def _stock_holdings(idx, rng, n=6):
    a = pd.DataFrame(0.0, index=idx, columns=[f"S{i}" for i in range(n)])
    for d in idx:
        pick = rng.permutation(n)
        a.loc[d, a.columns[pick[:2]]] = 0.5
        a.loc[d, a.columns[pick[2:4]]] = -0.5
    return {"weights": a, "returns": pd.DataFrame(rng.normal(0.01, 0.08, (len(idx), n)), index=idx,
                                                  columns=a.columns)}


def _stock_cfg(cfg):
    costs = {**cfg["costs"], "roll_cost": {"low": 0.0001, "mid": 0.0002, "high": 0.0005},
             "cost_scenarios": {**cfg["costs"]["cost_scenarios"], "tierF": {"low": 0.0005, "mid": 0.0012,
                                                                            "high": 0.0025}}}
    return {**cfg, "costs": costs, "sample": {**cfg["sample"], "eval_start_stock": "2009-01"}}


def test_tier_f_is_costed_from_its_holdings(cfg):
    from vmm import portfolio as P
    cfg = _stock_cfg(cfg)
    idx = pd.date_range("1994-06-30", periods=200, freq="ME")
    rng = np.random.default_rng(5)
    base = pd.Series(rng.normal(0.01, 0.05, 200), index=idx)
    W = pd.DataFrame({"unmanaged": 1.0, "bsc_rv126": rng.uniform(0.3, 1.9, 200)}, index=idx)
    h = _stock_holdings(idx, rng)
    out = PL.tier_returns("F", base, W, cfg, schedule=None, holdings=h)
    w = out["bsc_rv126|w"]
    tv = P.traded_value(w, "F", cfg["costs"]["base_turnover"], holdings=h)
    g = P.managed_gross(base, w, cfg["strategy"]["rf_spread_ann"])
    expected = P.managed_net(g, tv, 0.0012, cfg["costs"]["hedge_cost"], roll_cost=0.0002)
    assert np.allclose(out["bsc_rv126|net"], expected)
    assert np.allclose(out["bsc_rv126|traded"], tv["main"] + tv["roll"])


def test_tier_f_roll_cost_can_be_set_month_by_month(cfg):
    from vmm import portfolio as P
    cfg = _stock_cfg(cfg)
    idx = pd.date_range("1994-06-30", periods=200, freq="ME")
    rng = np.random.default_rng(5)
    base = pd.Series(rng.normal(0.01, 0.05, 200), index=idx)
    W = pd.DataFrame({"unmanaged": 1.0, "bsc_rv126": rng.uniform(0.3, 1.9, 200)}, index=idx)
    h = _stock_holdings(idx, rng)
    roll = pd.Series(rng.uniform(0.0002, 0.0006, 200), index=idx)
    out = PL.tier_returns("F", base, W, cfg, schedule=None, holdings=h, roll=roll)
    w = out["bsc_rv126|w"]
    tv = P.traded_value(w, "F", cfg["costs"]["base_turnover"], holdings=h)
    g = P.managed_gross(base, w, cfg["strategy"]["rf_spread_ann"])
    expected = P.managed_net(g, tv, 0.0012, cfg["costs"]["hedge_cost"], roll_cost=roll.reindex(w.index))
    assert np.allclose(out["bsc_rv126|net"], expected)


def test_stock_tiers_are_evaluated_from_their_own_start(cfg):
    cfg = _stock_cfg({**cfg, "sample": {"eval_start": "2005-01", "eval_end": "2014-12"}})
    data = _synthetic()
    rng = np.random.default_rng(9)
    days = data["factors"].loc["2003-01-01":].index
    d = pd.DataFrame({"F": rng.normal(0.0004, 0.01, len(days))}, index=days)
    m = pd.DataFrame({"F": (1 + d["F"]).groupby(days.to_period("M")).prod() - 1})
    m.index = m.index.to_timestamp(how="end").normalize()
    data["stock_tiers"] = {"daily": d, "monthly": m, "holdings": {"F": _stock_holdings(m.index, rng)},
                           "beta": pd.Series(dtype=float)}
    out = PL.run_all(data, cfg, schedule=None, forecasters=["rv21", "rv126"], tiers=(), reps=100,
                     stock_tiers=("F",))
    win = PL.common_months(out["F"]["returns"].loc["2009-01":"2014-12"])
    assert win.index[0] == pd.Timestamp("2009-01-31")
    assert ("bsc_rv126", "net") in out["F"]["perf"].index
    # the real-time Daniel-Moskowitz rule needs about eight years of the tier's own history (GJR forecasts,
    # volatility regression, scaling constant), so it is not yet available in 2009 and is left out of the comparison
    assert out["F"]["late_rules"] == ["dm_rt"]
    assert "dm_rt" not in out["F"]["snooping"]["family"]


def test_tier_returns_accept_a_monthly_cost_series(cfg):
    from vmm import portfolio as P
    cfg = _stock_cfg(cfg)
    idx = pd.date_range("1994-06-30", periods=200, freq="ME")
    rng = np.random.default_rng(8)
    base = pd.Series(rng.normal(0.01, 0.05, 200), index=idx)
    W = pd.DataFrame({"unmanaged": 1.0, "bsc_rv126": rng.uniform(0.3, 1.9, 200)}, index=idx)
    h = _stock_holdings(idx, rng)
    cost = pd.Series(rng.uniform(0.002, 0.006, 200), index=idx)  # e.g. statutory charges plus a measured half-spread
    out = PL.tier_returns("F", base, W, cfg, schedule=None, holdings=h, cost=cost)
    w = out["bsc_rv126|w"]
    tv = P.traded_value(w, "F", cfg["costs"]["base_turnover"], holdings=h)
    g = P.managed_gross(base, w, cfg["strategy"]["rf_spread_ann"])
    assert np.allclose(out["bsc_rv126|net"], P.managed_net(g, tv, cost, cfg["costs"]["hedge_cost"], roll_cost=0.0002))


def test_combination_is_left_out_when_its_training_window_is_too_short(cfg):
    cfg = _stock_cfg(cfg)
    cfg["sample"]["eval_start"] = "1998-01"  # only about 40 months of history before the evaluation
    idx = pd.date_range("1994-06-30", periods=200, freq="ME")
    rng = np.random.default_rng(2)
    base = pd.Series(rng.normal(0.01, 0.05, 200), index=idx)
    W = pd.DataFrame({"unmanaged": 1.0, "bsc_rv126": rng.uniform(0.3, 1.9, 200)}, index=idx)
    out = PL.tier_returns("FL", base, W, cfg, schedule=None)
    assert "cowy|net" not in out and "bsc_rv126|net" in out


def test_run_all_hands_each_tier_over_as_it_finishes(cfg):
    from vmm.forecasters import ml  # noqa: F401
    data = _synthetic()
    seen = []
    PL.run_all(data, cfg, schedule=None, forecasters=["rv21", "rv126"], tiers=("tier1", "tier2"), reps=50,
               on_tier=lambda tier, res: seen.append((tier, "perf" in res)))
    assert seen == [("tier1", True), ("tier2", True)]


def test_tier_returns_without_a_cap(cfg):
    cfg = {**cfg, "strategy": {**cfg["strategy"], "cap": None}}
    idx = pd.date_range("1994-06-30", periods=200, freq="ME")
    rng = np.random.default_rng(6)
    base = pd.Series(rng.normal(0.01, 0.05, 200), index=idx)
    W = pd.DataFrame({"unmanaged": 1.0, "bsc_rv126": rng.uniform(0.3, 3.5, 200)}, index=idx)
    out = PL.tier_returns("tier1", base, W, cfg, schedule=None)
    assert out["cowy|net"].notna().sum() > 50 and out["static_matched|w"].notna().sum() > 50


def test_iima_inputs_reproduce_the_main_run(cfg):
    """Robustness checks rebuild tier returns from iima_inputs; they must match run_all's construction exactly
    (buy-and-hold monthly returns, leg-reset trades, hedge ratio)."""
    data = _synthetic(years=20)
    out = PL.run_all(data, cfg, schedule=None, forecasters=["rv126", "rv21"], tiers=("tier1", "tier3_hedged"), reps=50)
    inp = PL.iima_inputs(data, cfg)
    for tier in ("tier1", "tier3_hedged"):
        W = out[tier]["weights"]
        again = PL.tier_returns(tier, inp["bases"][tier], W, cfg, None, **inp["kw"][tier])
        for c in ("unmanaged|net", "bsc_rv126|net", "bsc_rv126|traded"):
            pd.testing.assert_series_equal(again[c], out[tier]["returns"][c], check_names=False)
