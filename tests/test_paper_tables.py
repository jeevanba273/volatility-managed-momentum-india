import re

import numpy as np
import pandas as pd
import pytest

from vmm import paper_tables as PT

TIERS = PT.TIERS
PERF_COLS = ["mean_ann", "vol_ann", "sharpe", "sortino", "ce_ann", "skew", "kurt", "worst_month", "cvar5", "mdd", "n"]
HM_COLS = ["sharpe", "sharpe_unmanaged", "ce_gain", "mdd", "mdd_unmanaged", "p_boot", "n"]
STRATS = ["bsc_rv21", "bsc_rv63", "bsc_rv126", "bsc_ewma1", "bsc_ewma3", "bsc_ewma6", "bsc_gjr", "bsc_har", "bsc_shar",
          "bsc_lgbm", "bsc_chronos2", "mm_rt", "wang_yan", "semivol", "dm_rt", "cowy", "mm_full", "dm_full",
          "unmanaged", "cowy_uopt", "static_matched"]
FCS = ["rv21", "rv63", "rv126", "ewma1", "ewma3", "ewma6", "gjr", "har", "shar", "lgbm", "chronos2"]


def _perf_row(rng):
    return dict(zip(PERF_COLS, [*rng.normal(0.05, 0.02, 5), -0.5, 6.0, -0.15, -0.09, -0.4, 264]))


def _hm(rng, strategies, **extra):
    df = pd.DataFrame({c: rng.uniform(0.1, 0.9, len(strategies)) for c in HM_COLS}, index=strategies)
    df["n"] = 120
    return df.assign(**extra).rename_axis("strategy").reset_index()


def _extra(s):
    d = {"sharpe": 0.265, "sharpe_lo": -0.148, "sharpe_hi": 0.727, "p_zero": 0.313}
    if s != "unmanaged":
        d |= {"ce_opt": 0.007, "ce_opt_lo": -0.011, "ce_opt_hi": 0.032, "p_basic": 0.008,
              "p_vs_unmanaged": 0.123 if s == "cowy" else 0.037, "alpha_vs_unmanaged": 0.103 if s == "cowy" else 0.042,
              "t_alpha_vs_unmanaged": 2.123 if s == "cowy" else 2.517, "p_one_sided": 0.005,
              "tails": _tails_fixture()}
    return d


def _tails_fixture():
    return {"cvar5": {"diff": 0.071, "ci": [0.023, 0.125], "share_positive": 0.99},
            "worst": {"diff": 0.281, "ci": [0.044, 0.281], "share_positive": 0.98},
            "mdd": {"diff": 0.295, "ci": [0.067, 0.413], "share_positive": 0.97}}


@pytest.fixture
def res():
    rng = np.random.default_rng(0)
    idx = pd.date_range("1994-04-30", "2025-12-31", freq="ME")
    perf, tests, ret, be = {}, {}, {}, {}
    for t in TIERS:
        rows = [{"strategy": s, "kind": k, **_perf_row(rng), "ce_power": 0.01, "mean_w": 1.0}
                for s in STRATS for k in ("gross", "net")]
        perf[t] = pd.DataFrame(rows).set_index(["strategy", "kind"])
        trows = [{"strategy": s, "kind": k, "benchmark": "unmanaged", "sr_diff_z": 1.2, "sr_diff_p": 0.2,
                  "sr_diff_boot_p": 0.16, "jk_p": 0.2, "span_alpha_ann": 0.046, "span_t": 2.4, "span_beta": 0.5,
                  "span_appraisal": 0.3, "sr_diff_ci_lo": 0.004, "sr_diff_ci_hi": 0.12, "placebo_p": 0.01,
                  "static_boot_p": 0.2} for s in STRATS if s not in ("unmanaged", "cowy_uopt") for k in ("gross", "net")]
        tests[t] = pd.DataFrame(trows).set_index(["strategy", "kind"])
        gross = {s: rng.normal(0.008, 0.04, len(idx)) for s in STRATS}
        ret[t] = pd.DataFrame({f"{s}|gross": g for s, g in gross.items()}
                              | {f"{s}|net": g - 0.002 for s, g in gross.items()}  # costs paid: 0.2% a month
                              | {f"{s}|w": rng.uniform(0.3, 2.0, len(idx)) for s in STRATS}, index=idx)
        be[t] = pd.Series(0.0168, index=[s for s in STRATS if s not in ("unmanaged", "cowy", "cowy_uopt")])
    snoop = {t: {"family": STRATS[:16], "family_sharpe": {"p_familywise": 0.018, "best": "cowy", "t_max": 2.9,
                                                          "p_stepdown": {"cowy": 0.018}},
                 "mcs": {"members": ["cowy", "dm_rt"], "p_values": {"cowy": 1.0}},
                 "dsr_difference": {"best": "cowy", "dsr": 0.93},
                 "block_sensitivity": {"circular_3": 0.15, "circular_6": 0.16, "circular_12": 0.18,
                                       "circular_24": 0.2, "stationary_6": 0.17},
                 "leave_2008_09_out": {"sr_diff_boot_p": 0.05, "sr_diff_ann": 0.3, "months": 240},
                 "late_rules": ["dm_rt"] if t in PT.STOCK_TIERS else []} for t in TIERS}
    acc = pd.DataFrame({"qlike": 0.3, "mse": 1e-5, "qlike_ratio": rng.uniform(0.8, 1.2, 11), "dm_stat": -1.0,
                        "dm_p": 0.3, "mz_alpha": 0.001, "mz_beta": 0.8, "in_mcs": [True] * 5 + [False] * 6},
                       index=FCS)
    rep = pd.DataFrame([{"strategy": s, "period": p, **_perf_row(rng), "w_min": 0.2, "w_max": 2.0, "w_mean": 0.9,
                         "scale_turnover": 0.2, "first_month": "1994-10-31"}
                        for s in ("unmanaged", "bsc_uncapped", "mm_full", "dm_full") for p in ("1994-2025", "2004-2025")]
                       ).set_index(["strategy", "period"])
    cm_idx = pd.to_datetime(["1998-03-31", "2000-04-30", "2008-12-31", "2009-05-31"])
    crash = pd.DataFrame(rng.normal(-0.1, 0.05, (4, 12)), index=cm_idx,
                         columns=["wml", "winners", "losers", "unmanaged", "bsc_rv126", "bsc_ewma1", "bsc_har",
                                  "wang_yan", "semivol", "dm_rt", "mm_rt", "cowy"]).rename_axis("Date")
    ep = pd.DataFrame({"start": pd.to_datetime(["2000-02-29", "2008-10-31"]),
                       "trough": pd.to_datetime(["2001-11-30", "2009-05-31"]),
                       "end": pd.to_datetime(["2003-06-30", pd.NaT]), "depth": [-0.45, -0.38]})
    loss = pd.DataFrame(rng.normal(-0.2, 0.1, (2, 9)), columns=["unmanaged", "bsc_rv126", "bsc_ewma1", "bsc_har",
                                                                "wang_yan", "semivol", "dm_rt", "mm_rt", "cowy"])
    loss = loss.assign(start=ep.start, trough=ep.trough)
    rec = loss.drop(columns=["start"]).assign(end=ep.end)
    opt = pd.DataFrame([{"a0": 0.01, "a_B": -0.01, "b0": 0.1, "b_B": -0.3, "b_BU": -0.56, "t_a0": 2.0, "t_a_B": -1.0,
                         "t_b0": 1.0, "t_b_B": -2.0, "t_b_BU": -2.4, "n": 380}] * 3, index=["wml", "winners", "losers"])
    vperf = pd.DataFrame([_perf_row(rng) for _ in range(4)],
                         index=pd.Index(["unmanaged", "bsc_rv126", "bsc_vix", "bsc_vix_cond"], name="strategy"))
    vtests = pd.DataFrame({"sr_diff_boot_p": 0.2, "jk_p": 0.3, "span_alpha_ann": 0.03, "span_t": 1.5, "span_beta": 0.5,
                           "span_appraisal": 0.2}, index=pd.Index(["bsc_rv126", "bsc_vix", "bsc_vix_cond"],
                                                                  name="strategy"))
    vacc = acc.iloc[:3].set_axis(["rv126", "vix", "har"])
    robust = {
        "target_cap": _hm(rng, ["bsc_rv126", "cowy"] * 2, target_ann=[0.12, 0.12, 0.15, 0.15], cap=[2.0, 2.0, np.inf, np.inf],
                          w_mean=1.0, w_max=2.0, share_capped=0.1),
        "rebalance_refit": _hm(rng, ["bsc_rv126", "bsc_gjr"], check=["rebalance", "refit"], variant=["quarterly", "monthly"]),
        "costs_turnover": _hm(rng, ["bsc_rv126", "dm_rt", "cowy"], tier="tier1", scenario="mid", turnover=0.18,
                              breakeven=[0.0168, 0.01, np.nan]),
        "subperiods": _hm(rng, ["bsc_rv126", "dm_rt"], tier="tier1", period=["1994-2003", "2004-2014"]),
        "drift_headline": _hm(rng, ["bsc_rv126", "bsc_rv126"], release=["2025-12", "2025-09"], window="2004-01..2025-09"),
        "no_survivorship": _hm(rng, ["bsc_rv126", "bsc_rv126"], survivorship_adjusted=[True, False]),
        "index_managed": _hm(rng, ["managed", "managed"], scenario="mid", one_way_cost=0.001,
                             period=["live_2020-09_2025-12", "2006-01_2025-12"]),
        "singh": _hm(rng, ["singh", "bsc_rv126"] * 4, tier=["tier1"] * 2 + ["F"] * 2 + ["tier1"] * 2 + ["F"] * 2,
                     comparison=["per_month"] * 4 + ["cumulative"] * 4),
        "singh_states": {"tier1_per_month": {"both": 120, "long": 80, "short": 64},
                         "F_per_month": {"both": 100, "long": 60, "short": 44},
                         "tier1_cumulative": {"both": 250, "long": 10, "short": 4},
                         "F_cumulative": {"both": 196, "long": 5, "short": 3}},
        "stock_dm_late": _hm(rng, ["dm_rt", "bsc_rv126"] * 3, tier=["F", "F", "FL", "FL", "FH", "FH"],
                             window="2011-01..2025-12"),
        "stock_cost_stress": _hm(rng, ["bsc_rv126", "cowy"] * 2, costs=["scenario mid"] * 2
                                 + ["statutory + CS half-spread"] * 2, median_one_way=[np.nan, np.nan, 0.004, 0.004],
                                 breakeven=[np.inf, np.nan, np.inf, np.nan]),
        "stock_value_weighted": _hm(rng, ["bsc_rv126", "cowy"] * 2, weighting=["traded value"] * 2 + ["equal"] * 2),
        "stock_margin": _hm(rng, ["bsc_rv126", "cowy"], margin=0.25),
        "stock_construction": _hm(rng, ["bsc_rv126", "bsc_rv126"], leg_fraction=[0.2, 0.4]),
        "stock_cap1": _hm(rng, ["bsc_rv126"], cap=1.0),
        "stock_raw_zero_return": _hm(rng, ["bsc_rv126"], variant="raw prices"),
        "stock_ban_roll": _hm(rng, ["bsc_rv126"], variant="ban on the roll day", closed=421, held=22022,
                              months_with_closure=160),
        "stock_cash_dividends": _hm(rng, ["bsc_rv126"] * 6, tier=["FL"] * 3 + ["FH"] * 3,
                                    variant=["dividends", "dividends, borrowing at cash + 6%",
                                             "dividends, exposure capped at 1"] * 2, dividend_gain_ann=0.0136),
        "first_run": _hm(rng, ["bsc_rv126", "dm_rt", "cowy"], construction="daily rebalanced"),
        "drift": {k: {"corr_daily": 0.9986, "corr_monthly": 0.999, "mean_diff_ann": 0.001, "te_ann": 0.01,
                      "n_days": 7900, "start": "1993-10-01", "end": "2025-09-30"} for k in ("WML", "MF", "SMB", "HML")},
        "momentum_index": {"live_2020-09_2025-12": {"corr_index_winners": 0.9, "sharpe": {"index": 0.8,
                           "winners_leg": 0.9, "nifty50": 0.6}, "mean_ann": {"index": 0.2, "winners_leg": 0.2,
                           "nifty50": 0.1}, "vol_ann": {"index": 0.2, "winners_leg": 0.18, "nifty50": 0.14},
                           "beta_index_on_nifty50": 1.1, "n": 64}},
    }
    be0 = {t: pd.Series(0.0011, index=[s for s in STRATS if s != "cowy_uopt"]) for t in TIERS}
    return {"perf": perf, "tests": tests, "returns": ret, "breakeven": be, "breakeven_zero": be0, "snooping": snoop,
            "accuracy": acc,
            "link": {"spearman_rho": -0.13, "p": 0.71, "n": 11}, "replication": rep, "crash_months": crash,
            "episodes": ep, "episodes_loss": loss, "episodes_recovery": rec, "option_regressions": opt,
            "vix_perf": vperf, "vix_tests": vtests, "vix_accuracy": vacc, "robust": robust,
            "eval_window": ("2004-01", "2025-12"), "eval_window_stock": ("2009-01", "2025-12"),
            "nse_check": _nse_check(), "stock_check": _stock_check(),
            "crash_months_futures": pd.DataFrame(
                rng.normal(-0.1, 0.05, (3, 7)), index=pd.to_datetime(["2009-04-30", "2009-05-31", "2020-06-30"]),
                columns=["F", "winners", "losers", "w_bsc", "unmanaged", "bsc_rv126", "cowy"]),
            "option_regressions_futures": opt.rename(index={"wml": "F"}),
            "inference_extra": {t: {s: _extra(s) for s in ("unmanaged", "static_matched", "bsc_rv126", "dm_rt", "cowy")}
                                | {"bsc_vs_constant_tails": _tails_fixture(),
                                   "bsc_vs_constant": {"p_two_sided": 0.054, "p_one_sided": 0.004}} for t in TIERS},
            "size_study": {t: _size_fixture(t) for t in ("tier1", "F")},
            "test_power": {t: {"one_sided_by_block": {"vs_unmanaged": {"3": 0.011, "6": 0.007, "12": 0.009, "24": 0.004},
                                                      "vs_constant": {"3": 0.006, "6": 0.004, "12": 0.005, "24": 0.002}},
                               "power": {"one_sided": {"0.1": 0.12, "0.2": 0.25, "0.3": 0.45, "0.4": 0.66, "0.5": 0.83,
                                                       "0.6": 0.93},
                                         "studentised": {"0.1": 0.2, "0.2": 0.3, "0.3": 0.4, "0.4": 0.5, "0.5": 0.6,
                                                         "0.6": 0.7},
                                         "mde_one_sided": 0.482, "n": 264},
                               "garch_size": {"two_sided": {"reject_05": 0.061, "reject_10": 0.112,
                                                            "reject_05_up": 0.031, "reject_05_down": 0.03},
                                              "one_sided": {"reject_05": 0.052, "reject_10": 0.101}, "sims": 1000}}
                           for t in ("tier1", "F")},
            "crash_audit": pd.DataFrame([
                {"month": "2009-05-31", "symbol": s, "leg": "losers", "weight": -0.014, "futures_return": r,
                 "cash_return": r + 0.01, "yahoo_return": (r + 0.02) if s != "EVERONN" else np.nan,
                 "yahoo_minus_ours": 0.01 if s != "EVERONN" else np.nan, "adjustment": np.nan,
                 "contribution": -0.014 * r, "book_return": -0.444}
                for s, r in (("PATELENG", 1.221), ("ABAN", 1.2), ("HCC", 1.118), ("EVERONN", 1.091))]),
            "crash_audit_summary": {"months": 9, "stock_months": 45, "on_yahoo": 38, "within_1pp": 36,
                                    "over_5pp": 0, "max_abs_diff": 0.026, "with_adjustment": 0,
                                    "losers_share": 0.911, "median_share_of_month_loss": 0.343},
            "minimum_capital": {"bsc_rv126": {"2009-01 to 2015-10": {"median_crore": 1.37, "p90_crore": 2.80},
                                              "2015-11 to 2025-12": {"median_crore": 2.80, "p90_crore": 3.98}}},
            "mechanism": {t: {k: {"diff_ann": -0.299, "t": -2.18, "n": 204} for k in
                              ("long_short", "long_short_without_2009", "winners", "winners_without_2009", "losers",
                               "losers_without_2009")}
                          | ({"timing_by_leg": {"winners": {"mean_ann": 0.0132, "t": 0.55, "n": 204},
                                                "losers": {"mean_ann": 0.0383, "t": 1.23, "n": 204},
                                                "total": {"mean_ann": 0.0515, "t": 2.73, "n": 204}}}
                             if t in ("tier1", "F") else {}) for t in TIERS},
            "terciles": pd.DataFrame([{"tier": t, "tercile": k, "forecast_vol_ann": 0.1 * k, "mean_ann": 0.2 - 0.1 * k,
                                       "vol_ann": 0.1 * k, "n": 68, "sharpe": (0.2 - 0.1 * k) / (0.1 * k)}
                                      for t in TIERS for k in (1, 2, 3)])}


def _size_fixture(t):
    one = {"tier1": (0.354, 0.006, 0.319, 0.007), "F": (0.067, 0.003, 0.136, 0.003)}[t]
    rej = {"studentised": {"reject_05": 0.237, "reject_10": 0.30, "reject_05_up": 0.01, "reject_05_down": 0.227},
           "basic": {"reject_05": 0.255, "reject_10": 0.33, "reject_05_up": 0.02, "reject_05_down": 0.235},
           "one_sided": {"reject_05": 0.048, "reject_10": 0.094}}
    return rej | {"calibrated": {"studentised": one[0], "one_sided": one[1]},
                  "vs_constant": rej | {"calibrated": {"studentised": one[2], "one_sided": one[3]}},
                  "outer": 1000, "inner": 999, "block": 6}


def _nse_check():
    per = {"2003-2005": 1, "2006-2016": 2, "2017-": 3}
    return {"cash_rows": 5000000, "cash_days": 5900, "first_day": "2001-11-01", "last_day": "2025-12-31",
            "futures_rows": 3000000, "futures_symbols": 450, "symbol_changes_in_file": 1088,
            "cash_rows_under_an_older_symbol": 600000, "stocks_with_an_older_symbol": 500,
            "futures_factor": {"stock_days_observed": 900000, "adjustments": 250, "adjustments_of_30pct_or_more": 150,
                               "share_of_those_at_a_standard_ratio": 0.93},
            "records": {"price_factors": 1339, "aligned": 1229, "confirmed_by_the_opening_gap": 1197,
                        "unparseable_actions": 3, "demergers_and_arrangements": 561, "aligned_arrangements": 514},
            "records_vs_futures": {k: {"records_on_futures_days": 10 * v, "share_matching_futures_factor": 0.97,
                                       "share_where_futures_show_no_adjustment": 0.02,
                                       "futures_adjustments_of_30pct_or_more": 5 * v,
                                       "share_with_a_record_within_3_days": 0.98} for k, v in per.items()},
            "detector_vs_futures": {k: {"detections_on_futures_days": 10 * v, "share_confirmed_by_futures": 0.98,
                                        "share_where_futures_show_no_adjustment": 0.01,
                                        "share_of_futures_adjustments_detected": 0.84} for k, v in per.items()},
            "factors_used": {f"{src} {k}": 10 * v for src in ("futures", "zero_return", "record", "detected")
                             for k, v in per.items()}}


def _stock_check():
    return {"months": 276, "first": "2003-01-31", "last": "2025-12-31",
            "stocks_with_futures": {"min": 29, "median": 178.5, "max": 266},
            "stocks_per_leg": {"winners_median": 53.0, "losers_median": 52.0, "winners_min": 9, "losers_min": 8},
            "months_with_a_name_kept_out_by_ban": 22, "corr_F_with_iima_tier2": 0.77, "corr_F_with_iima_tier1": 0.83,
            "half_spread_pct_median": {"F_futures": 0.38, "FL_cash": 0.40}}


def test_tables_compile_snippets(res):
    tabs = PT.build_all(res)
    expected = {"descriptives", "crash_months", "replication", "headline", "family", "snooping", "forecast_accuracy",
                "costs", "episodes", "option_regression", "vix", "rob_target_cap", "rob_rebalance_refit",
                "rob_costs_turnover", "rob_subperiods", "rob_data", "rob_index",
                "inference", "family_futures", "nse_data", "rob_singh", "rob_stock", "crash_months_futures",
                "rob_stock_other", "rob_subperiods_stock"}
    assert expected <= set(tabs)
    for name, tex in tabs.items():
        assert "\\begin{table}" in tex and f"\\label{{tab:{name}}}" in tex, name
        assert tex.count("\\begin{tabular}") == tex.count("\\end{tabular}") == 1, name
        assert not re.search(r"\b(nan|inf)\b", tex.lower()), name
        body = tex.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
        for line in body.strip().splitlines():
            if line.startswith("\\multicolumn") or line.startswith("\\addlinespace") or line.startswith("\\cmidrule"):
                continue
            ncols = tex.split("\\begin{tabular}{", 1)[1].split("}", 1)[0]
            width = sum(ch in "lcrS" for ch in ncols)
            assert line.count("&") == width - 1, (name, line)


def test_number_format():
    assert PT.num(1548.2) == "1{,}548"
    assert PT.num(0.12345, 2) == "0.12"
    assert PT.num(-0.5, 2) == "$-$0.50"
    assert PT.num(float("nan")) == "--"
    assert PT.num(None) == "--"
    assert PT.pct(0.04688) == "4.7"
    assert PT.pct(-0.2970) == "$-$29.7"
    assert PT.pct(1.17) == "117.0"  # percentages keep their decimal below 1,000
    assert PT.pval(0.0004) == "$<$0.001"
    assert PT.stars(0.04) == "$^{**}$" and PT.stars(0.2) == ""


def test_figures_write_pdfs(res, tmp_path):
    from vmm import figures as FG
    idx = res["returns"]["tier1"].index
    rng = np.random.default_rng(3)
    res["forecasts"] = pd.DataFrame({"rv126": rng.uniform(1e-4, 4e-3, len(idx))}, index=idx)
    res["realised_variance"] = pd.Series(rng.uniform(1e-4, 4e-3, len(idx)), index=idx)
    paths = FG.build_all(res, tmp_path)
    assert {p.name for p in paths} == {"growth.pdf", "weights_vol.pdf", "drawdowns.pdf", "episodes.pdf",
                                       "accuracy_value.pdf", "growth_futures.pdf", "drawdowns_futures.pdf"}
    for p in paths:
        assert p.exists() and p.read_bytes()[:4] == b"%PDF"


def test_descriptives_evaluation_rows_use_common_months(res):
    ret = res["returns"]["tier2"]
    ret.loc["2010-03-31", "bsc_rv126|net"] = np.nan  # a month without a managed return
    tex = PT.descriptives(res)
    row = [ln for ln in tex.splitlines() if ln.startswith("Tier 2 & 2004-01")][0]
    assert row.rstrip(" \\").split("&")[-1].strip() == "263"  # 264 evaluation months minus the missing one



def test_cost_multipliers_come_from_the_costs_paid(res):
    # every strategy pays 0.2% a month in the fixture, so k to zero Sharpe = mean gross / 0.002
    t, (s0, s1) = "F", res["eval_window_stock"]
    g = res["returns"][t]["bsc_rv126|gross"].loc[s0:s1].mean()
    assert PT.num(g / 0.002) in PT.costs(res)


def test_headline_shows_every_tier_and_the_constant_exposure_benchmark(res):
    tex = PT.headline(res)
    for t in PT.TIERS:
        assert PT.TIER_LABEL[t] in tex
    assert PT.STRAT_LABEL["static_matched"] in tex



def test_option_regression_adds_the_futures_tier(res):
    tex = PT.option_regression(res)
    assert "Tier F" in tex and tex.count("$N$") == 1


def test_paper_facts_from_saved_results():
    idx = pd.date_range("2008-11-30", periods=6, freq="ME")
    retF = pd.DataFrame({"unmanaged|traded": [0, 4.8, 5.2, 4.8, 5.2, 5.0], "bsc_rv126|w": [1, 0.5, 1.5, 1, 1, 1],
                         "cowy|w": [1, -0.5, 1, 1, -1, 1]}, index=idx)
    retFL = pd.DataFrame({"unmanaged|traded": [0, 0.4, 0.6, 0.4, 0.6, 0.5]}, index=idx)
    counts = pd.DataFrame({"with_futures": [50, 60, 70, 80, 90, 100], "winners": 9, "losers": 8,
                           "kept_out_by_ban": [0, 1, 0, 2, 0, 0]}, index=idx)
    f = PT.paper_facts(retF, retFL, counts, ("2009-01", "2009-04"))
    # window months January to April 2009; tier F trades 4 units a month in rolls, the rest is turnover
    assert f["turnover_F"] == pytest.approx(((5.2 - 4) + (4.8 - 4) + (5.2 - 4) + (5.0 - 4)) / 4 / 4)
    assert f["turnover_FL"] == pytest.approx((0.6 + 0.4 + 0.6 + 0.5) / 4 / 2)
    assert f["mean_w_bsc_F"] == pytest.approx(1.125) and f["share_cowy_short_F"] == pytest.approx(0.25)
    assert f["stocks_with_futures"]["2009-01"] == 70 and f["ban_names_kept_out"] == 3


def test_trading_facts_average_value_traded_in_window():
    idx = pd.date_range("2003-11-30", periods=5, freq="ME")
    ret = pd.DataFrame({"unmanaged|traded": [9.0, 0.6, 0.8, 0.7, 9.0], "bsc_rv126|traded": [9.0, 0.5, 1.1, 0.9, 9.0]},
                       index=idx)
    f = PT.trading_facts(ret, ("2003-12", "2004-02"))
    assert f == pytest.approx({"unmanaged": 0.7, "bsc_rv126": 2.5 / 3})


def test_exposure_extremes_report_dates_weights_and_forecast_volatility():
    idx = pd.date_range("2003-12-31", periods=4, freq="ME")
    ret = pd.DataFrame({"bsc_rv126|w": [9.0, 0.5, 1.5, 1.0]}, index=idx)
    # forecasts are labelled by the month they forecast (made at the end of the month before), like the weights
    fc = pd.Series([0.0001, 0.0048, 0.0004, 0.0010], index=idx)
    f = PT.exposure_extremes(ret, fc, ("2004-01", "2004-03"))
    assert f["min"] == {"month": "2004-01", "w": 0.5, "forecast_vol": pytest.approx(np.sqrt(12 * 0.0048))}
    assert f["max"] == {"month": "2004-02", "w": 1.5, "forecast_vol": pytest.approx(np.sqrt(12 * 0.0004))}


def _data_row(tex: str, start: str) -> str:
    return next(line for line in tex.splitlines() if line.startswith(start))


def test_crash_months_show_buy_and_hold_unmanaged_and_bsc_exposure(res):
    tex = PT.crash_months(res)
    assert "Unm." in tex and "BSC $w$" in tex
    w = res["returns"]["tier1"].loc["1998-03-31", "bsc_rv126|w"]
    assert f"{w:.2f}" in _data_row(tex, "1998-03")


def test_episodes_report_mean_bsc_exposure_over_the_loss_phase(res):
    tex = PT.episodes(res)
    w = res["returns"]["tier1"]["bsc_rv126|w"]
    m = w.loc[(w.index > "2000-02-29") & (w.index <= "2001-11-30")].mean()
    assert "BSC $w$" in tex and f"{m:.2f}" in _data_row(tex, "2000-02")


def test_vix_note_reports_log_correlation_of_each_forecast(res):
    res["vix_accuracy"] = res["vix_accuracy"].assign(log_corr=[0.561, 0.334, 0.620])
    tex = PT.vix(res)
    assert "log" in tex and "0.33" in tex and "0.56" in tex and "0.62" in tex


def test_episodes_leave_exposure_blank_when_bsc_has_no_return_for_the_episode(res):
    res["episodes_loss"].loc[0, "bsc_rv126"] = np.nan
    cells = _data_row(PT.episodes(res), "2000-02").split("&")
    assert cells[9].strip() == "--"


@pytest.mark.parametrize("name", ["headline", "inference", "snooping", "rob_stock", "rob_singh"])
def test_wide_tables_use_the_compact_layout(res, name):
    first = PT.build_all(res)[name].splitlines()[0]
    assert r"\footnotesize\setlength{\tabcolsep}{3pt}" in first


def test_rob_stock_note_gives_the_average_exposure_of_late_dm(res):
    dm = res["robust"]["stock_dm_late"]
    res["robust"]["stock_dm_late"] = dm.assign(w_mean=[0.083, 0.93, 0.41, 0.95, 0.27, 0.9])
    tex = PT.rob_stock_other(res)
    assert "average exposure" in tex and "0.08 (tier F)" in tex and "0.41 (tier FL)" in tex


def test_family_caption_keeps_the_tier_letter_upper_case(res):
    tex = PT.build_all(res)["family_futures"]
    assert r"\caption{The strategy family: tier F after costs}" in tex


def _row_of(tex: str, label: str, after: str | None = None) -> str:
    lines = tex.splitlines()
    start = next(i for i, l in enumerate(lines) if after in l) if after else 0
    return next(l for l in lines[start:] if l.startswith(label))


def test_headline_reports_ce_gain_at_optimal_leverage_and_no_significance_stars(res):
    tex = PT.headline(res)
    assert r"$\Delta$CE$^{*}$" in tex and "$^{**}$" not in tex.split(r"\midrule")[1].split(r"\bottomrule")[0]


def test_headline_shows_the_one_sided_p_value_and_no_alpha(res):
    tex = PT.headline(res)
    assert "$p_1$" in tex and r"$\alpha$" not in tex.split(r"\midrule")[0]
    assert "0.005" in _row_of(tex, "Barroso--Santa-Clara")


def test_combination_is_tested_against_the_unmanaged_series_like_every_rule(res):
    for tex in (PT.headline(res), PT.family(res, "F", "family_futures")):
        row = _row_of(tex, "Cederburg et al.", after="Tier F" if "Headline" in tex else None)
        assert "0.123" in row
    assert "10.3" in _row_of(PT.family(res, "F", "family_futures"), "Cederburg et al.")


def test_inference_table_reports_the_managed_sharpe_ratio_and_the_value_of_timing(res):
    tex = PT.inference(res)
    assert "[$-$0.15, 0.73]" in tex and "[$-$1.1, 3.2]" in tex


def test_tercile_table_has_one_row_per_tier(res):
    tex = PT.terciles(res)
    body = tex.split(r"\midrule")[1].split(r"\bottomrule")[0]
    assert sum(1 for l in body.splitlines() if l.startswith("Tier")) == len(TIERS)


def test_rob_stock_shows_the_margin_stress(res):
    tex = PT.rob_stock(res)
    assert "margin" in tex and sum(1 for l in tex.splitlines() if "25\\% margin" in l) == 2


def test_rob_data_shows_the_first_run_construction(res):
    tex = PT.rob_data(res)
    assert sum(1 for l in tex.splitlines() if l.startswith("Rebalanced daily")) == 3


def test_nse_table_shows_where_the_futures_show_no_adjustment(res):
    tex = PT.nse_data(res)
    row = next(l for l in tex.splitlines() if "futures show no adjustment" in l and "records" not in l.lower()[:5])
    assert "2.0" in row


def test_rob_stock_shows_both_spread_estimators(res):
    cs = res["robust"]["stock_cost_stress"]
    base = cs[cs["costs"] == "statutory + CS half-spread"]
    extra = [base.assign(costs="statutory + AR half-spread", median_one_way=0.006),
             base.assign(costs="statutory + CS averaged half-spread", median_one_way=0.001),
             base.assign(costs="statutory + AR averaged half-spread", median_one_way=0.0005)]
    res["robust"]["stock_cost_stress"] = pd.concat([cs, *extra], ignore_index=True)
    tex = PT.rob_stock(res)
    for label in ("CS clipped (0.40)", "AR clipped (0.60)", "CS averaged (0.10)", "AR averaged (0.05)"):
        assert sum(1 for l in tex.splitlines() if label in l) == 2, label
    assert "close to zero" not in tex and "noise" in tex


def test_rob_stock_shows_leg_sizes_and_the_exposure_cap(res):
    tex = PT.rob_stock(res)
    assert sum(1 for l in tex.splitlines() if "legs of 20\\%" in l or "legs of 40\\%" in l) == 2
    assert sum(1 for l in tex.splitlines() if l.startswith("Tier F &") and "exposure capped at 1" in l) == 1


def test_tails_table_reports_intervals_for_each_long_short_tier(res):
    tex = PT.tails(res)
    body = tex.split(r"\midrule")[1].split(r"\bottomrule")[0]
    rows = [l for l in body.splitlines() if l.startswith("Tier")]
    # two stacked panels (against the unmanaged series, against the constant exposure), one row per tier in each
    assert len(rows) == 2 * len(TIERS) and "[2.3, 12.5]" in rows[0] and "[2.3, 12.5]" in rows[len(TIERS)]
    assert "Against the constant exposure" in body and r"\begin{tabular}{lrrrr}" in tex


def test_tails_table_gives_no_bootstrap_interval_for_the_worst_month_or_drawdown(res):
    # the bootstrap is not valid for a sample extreme (the worst month) or for the path-dependent drawdown:
    # the fixture's worst-month interval [4.4, 28.1] ends at its own estimate, so only the expected shortfall
    # gets an interval
    tex = PT.tails(res)
    assert "[4.4, 28.1]" not in tex and "[6.7, 41.3]" not in tex
    assert tex.count(r"90\% interval") == 1


def test_mechanism_table_reports_the_long_short_series_and_the_legs(res):
    tex = PT.mechanism(res)
    assert "Losers" in tex and "Winners" in tex and "$-$29.9" in tex and "($-$2.18)" in tex


def _ncols(spec: str) -> int:
    spec = re.sub(r"p\{[^}]*\}", "p", spec)
    return sum(1 for ch in spec if ch in "lrcp")


def test_no_table_spans_more_columns_than_it_has(res):
    for name, tex in PT.build_all(res).items():
        start = tex.index(r"\begin{tabular}{") + len(r"\begin{tabular}{")
        depth, j = 1, start
        while depth:
            depth += {"{": 1, "}": -1}.get(tex[j], 0)
            j += 1
        n = _ncols(tex[start:j - 1])
        spans = [int(k) for k in re.findall(r"\\multicolumn\{(\d+)\}", tex)]
        assert all(s <= n for s in spans), (name, n, spans)
        for line in tex.splitlines():
            if line.endswith(r"\\") and "&" in line and "multicolumn" not in line:
                assert line.count("&") <= n - 1, (name, line[:60])


def test_combination_without_its_like_for_like_test_shows_missing(res):
    del res["inference_extra"]["F"]["cowy"]
    row = _row_of(PT.headline(res), "Cederburg et al.", after="Tier F")
    cells = [c.strip() for c in row.rstrip("\\ ").split("&")]
    assert cells[7] == "--"


def test_rob_stock_shows_the_rebuild_with_raw_prices_on_zero_return_days(res):
    tex = PT.rob_stock(res)
    assert sum(1 for l in tex.splitlines() if l.startswith("Tier F &") and "raw prices, rebuilt" in l) == 1


def test_inference_table_reports_calibrated_p_values_and_drops_the_normal_theory_test(res):
    tex = PT.inference(res)
    t1 = [l for l in tex.splitlines() if l.startswith("Tier 1 &")]
    tf = [l for l in tex.splitlines() if l.startswith("Tier F &")]
    # panel A: two-sided 0.160 (b=6) with its calibrated 0.354, one-sided 0.005 with its calibrated 0.006
    assert "0.354" in t1[0] and "0.006" in t1[0] and "0.067" in tf[0] and "0.003" in tf[0]
    assert "JK" not in tex and "Cal." in tex
    assert "Basic" not in tex  # mis-sized here; its size is in the size table
    # panel B: the timing test against the constant exposure is one-sided, with its calibrated value
    assert "0.004" in t1[1] and "0.007" in t1[1]
    t2 = [l for l in tex.splitlines() if l.startswith("Tier 2 &")]
    assert t2[0].count("--") >= 2  # no calibration outside tiers 1 and F


def test_timing_table_separates_timing_from_holding_less(res):
    tex = PT.timing(res)
    tf = [l for l in tex.splitlines() if l.startswith("Tier F &")][0]
    # managed, constant-exposure and unmanaged Sharpe ratios, the gain over the constant exposure by leg
    assert "5.1" in tf and "3.8" in tf and "1.3" in tf and "(2.73)" in tf and "(1.23)" in tf
    t2 = [l for l in tex.splitlines() if l.startswith("Tier 2 &")][0]
    assert "--" in t2  # legs not available
    assert "0.004 & 0.054" in tf  # one- and two-sided p-values against the constant exposure


def test_rob_stock_adds_the_ban_on_the_roll_day_and_cash_tiers_with_dividends(res):
    assert sum(1 for l in PT.rob_stock(res).splitlines() if "ban on the roll day" in l) == 1
    assert "421" in PT.rob_stock(res)
    tex = PT.rob_stock_other(res)
    panel = tex.split("with dividends", 1)[1]  # rows after the panel title
    assert sum(1 for l in panel.splitlines() if l.startswith("Tier FL &")) == 3
    assert sum(1 for l in panel.splitlines() if l.startswith("Tier FH &")) == 3
    assert "Tier FL & BSC & dividends, " not in tex  # short labels: the panel title says dividends
    assert "1.4" in tex  # dividend gain, per cent a year
    assert "cash + 6\%" in tex and "cash + 6%" not in tex  # a bare % would comment out the rest of the row


def test_size_table_reports_rejection_rates_for_both_comparisons(res):
    tex = PT.size(res)
    rows = [l for l in tex.splitlines() if l.startswith("Tier 1 &") or l.startswith("Tier F &")]
    assert len(rows) == 4 and "23.7" in rows[0] and "4.8" in rows[0]


def test_subperiod_table_is_compact_enough_to_fit_a_page(res):
    assert r"\footnotesize" in PT.rob_subperiods(res).splitlines()[0]


def test_long_robustness_tables_are_split_so_each_fits_a_page(res):
    st, other = PT.rob_stock(res), PT.rob_stock_other(res)
    assert "Daniel--Moskowitz dynamic" not in st and "Tier FL &" not in st
    assert "Daniel--Moskowitz dynamic" in other and "Tier FL &" in other
    sub, sub_st = PT.rob_subperiods(res), PT.rob_subperiods_stock(res)
    assert "Tier F:" not in sub and "Tier 1:" in sub
    for line in (l for l in sub_st.splitlines() if l.startswith("\multicolumn")):
        assert "Tier F" in line or "Tier FL" in line or "Tier FH" in line or "Tier 1" not in line


def test_costs_table_gives_the_one_way_cost_at_which_the_managed_sharpe_ratio_is_zero(res):
    tex = PT.costs(res)
    tf = [l for l in tex.splitlines() if l.startswith("Tier F &")][0]
    assert tf.rstrip(" \\").endswith("0.11")  # last column: zero-Sharpe one-way cost, per cent
    assert "SR$=0$" in tex


def test_nse_data_note_keeps_a_half_in_the_median_count(res):
    assert "median 178.5" in PT.nse_data(res)


def test_log_axis_labels_only_one_two_five_values():
    from vmm import figures as FG
    assert [FG._log_tick_label(v) for v in (0.4, 0.5, 0.9, 1.0, 2.0, 3.0, 5.0, 7.0)] == ["", "0.5", "", "1", "2", "",
                                                                                       "5", ""]


def test_option_regression_shows_the_monthly_held_tier_1_series_beside_the_published_factor(res):
    opt = res["option_regressions"]
    res["option_regressions"] = pd.concat([opt, opt.loc[["wml"]].rename(index={"wml": "tier1"})])
    tex = PT.option_regression(res)
    assert "Tier 1, held monthly" in tex and "rebalance" in tex  # the note says why WML differs from the legs


def test_table_notes_take_the_number_of_pseudo_samples_from_the_simulation(res):
    assert "1{,}000 pseudo-samples" in PT.inference(res) and "1{,}000 pseudo-samples" in PT.size(res)
    for t in res["size_study"]:
        res["size_study"][t] = {**res["size_study"][t], "outer": 5000}
    assert "5{,}000 pseudo-samples" in PT.inference(res)


def test_crash_audit_table_lists_the_three_largest_losses_per_month_with_both_sources(res):
    tex = PT.crash_audit(res)
    rows = [l for l in tex.splitlines() if l.startswith("2009-05")]
    assert len(rows) == 3 and "PATELENG" in rows[0] and "EVERONN" not in tex  # top three by loss only
    assert "122.1" in rows[0] and "$-$44.4" in tex  # futures return and the book's return that month, per cent
    assert "38 of the 45" in tex and "36" in tex  # coverage and agreement in the note


def test_stepdown_table_gives_each_rule_s_romano_wolf_p_value_and_names_mcs_exclusions(res):
    res["snooping"]["tier1"]["mcs"] = [s for s in res["snooping"]["tier1"]["family"] if s != "bsc_gjr"] + ["unmanaged"]
    tex = PT.stepdown(res)
    assert "0.018" in tex  # the fixture's stepdown p-value for COWY
    body = tex.split(r"\midrule")[1].split(r"\bottomrule")[0]
    assert sum(1 for l in body.splitlines() if l.strip().endswith("\\\\")) == len(res["snooping"]["tier1"]["family"])
    assert "GJR" in tex.split(r"\begin{tablenotes}")[1]  # the rule left out of tier 1's confidence set is named


def test_power_table_reports_block_lengths_model_based_size_and_power(res):
    tex = PT.power(res)
    rows = [l for l in tex.splitlines() if l.startswith("Tier 1") or l.startswith("Tier F")]
    assert any("0.011" in l and "0.004" in l for l in rows)  # one-sided p by block length
    assert any("6.1" in l and "5.2" in l for l in rows)  # GARCH-t model: rejection rates, per cent
    assert any("83.0" in l and "0.48" in l for l in rows)  # power at a gap of 0.5 and the detectable gap


def test_p_values_below_the_printed_precision_are_shown_as_less_than_a_thousandth():
    assert PT.pval(0.0001) == "$<$0.001" and PT.pval(0.0049) == "0.005" and PT.pval(0.0005) == "0.001"


def _measured():
    years = {2011: 0.00036, 2012: 0.00026}
    return {"futures": {"median_half_spread_by_year": years, "measured_by_year": {2011: 189, 2012: 265},
                        "median_half_spread": {"month_end_15_00_15_30": 0.000225},
                        "measured_at_least_10_bars_in_window": 454,
                        "roll_median_half_spread_by_year": {2011: 0.0004, 2012: 0.0003},
                        "roll_measured_by_year": {2011: 50, 2012: 60},
                        "roll_median_half_spread_both_contracts": 0.00035, "roll_stock_days_both_contracts": 110,
                        "same_stock_months_daily_estimators_median_half": {"cs_clipped": 0.0038, "cs_averaged": 0.0009,
                                                                            "ar_clipped": 0.0059, "ar_averaged": 0.0},
                        "same_stock_months_intraday_median_half": 0.00023,
                        "requested_stock_days_all": 7980, "no_bars_all": 457, "no_bars_renamed_or_left": 322,
                        "same_stock_days_cash": {"stock_days": 2000, "futures_median_half": 0.0002,
                                                 "cash_median_half": 0.00024, "share_futures_wider": 0.38}},
            "cash": {"median_half_spread_by_year_month_end_close": {2016: 0.0003}},
            "quotes": {"day": "2026-12-04", "windows": {"futures": "15:00-15:30", "cash": "15:00-15:15"},
                       "futures": {"instruments": 200, "median_quoted_half": 0.0003, "median_minute_bar_half": 0.00025,
                                   "rank_correlation": 0.7},
                       "cash": {"instruments": 190, "median_quoted_half": 0.0002, "median_minute_bar_half": 0.0002,
                                "rank_correlation": 0.8}}}


def test_measured_spreads_table_lists_each_year_and_the_quote_check(res):
    res["measured_spreads"] = _measured()
    tex = PT.build_all(res)["spreads"]
    assert r"\label{tab:spreads}" in tex and tex.count(r"\begin{tabular}") == 1
    rows = [l for l in tex.splitlines() if l.startswith("2011") or l.startswith("2012") or l.startswith("2016")]
    assert len(rows) == 3 and "0.036" in rows[0] and "0.040" in rows[0] and "189" in rows[0]
    assert rows[2].count("--") >= 2  # 2016: cash only
    assert "4 December 2026" in tex and "15:00--15:15" in tex and "0.70" in tex
    assert "457 of the 7{,}980" in tex and "5.7\\%" in tex and "70\\%" in tex
    assert "long or short" in tex and "stocks bought" not in tex and "not comparable" in tex
    assert not re.search(r"\b(nan|inf)\b", tex.lower())


def test_measured_spreads_table_needs_the_measurements(res):
    assert "spreads" not in PT.build_all(res)


def test_rob_stock_describes_the_one_minute_futures_costs(res):
    cs = res["robust"]["stock_cost_stress"]
    base = cs[cs["costs"] == "statutory + CS half-spread"]
    res["robust"]["stock_cost_stress"] = pd.concat(
        [cs, base.assign(costs="statutory + intraday futures half-spread", median_one_way=0.0003)], ignore_index=True)
    tex = PT.rob_stock(res)
    assert sum(1 for l in tex.splitlines() if "one-minute futures (0.03)" in l) == 2
    assert "one-minute bars" in tex and "before February 2011" in tex
    assert "plus a measured half-spread" in tex and "measured high--low half-spread" not in tex


def test_rob_stock_shows_the_minute_bar_costs_scaled_to_quoted_spreads(res):
    cs = res["robust"]["stock_cost_stress"]
    base = cs[cs["costs"] == "statutory + CS half-spread"]
    res["robust"]["stock_cost_stress"] = pd.concat(
        [cs, base.assign(costs="statutory + intraday futures half-spread", median_one_way=0.0003),
         base.assign(costs="statutory + intraday futures half-spread, scaled to quotes", median_one_way=0.00045,
                     quote_ratio=0.6118)], ignore_index=True)
    tex = PT.rob_stock(res)
    assert sum(1 for l in tex.splitlines() if "& quote-scaled (0.04)" in l) == 2
    assert "divided by 0.61" in tex and "Quote-scaled: the one-minute half-spreads" in tex
