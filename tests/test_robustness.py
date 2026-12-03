import numpy as np
import pandas as pd
import pytest

from vmm import robustness as RB
from vmm.forecasters import econometric as E


def test_quarterly_hold():
    idx = pd.date_range("2020-01-31", periods=7, freq="ME")
    w = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], index=idx)
    q = RB.quarterly_hold(w)
    assert list(q.to_numpy()) == [1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 7.0]  # set in Jan, Apr, Jul


def test_monthly_refit_cutoff():
    assert E.fit_cutoff(pd.Timestamp("2010-05-31"), refit="monthly") == pd.Timestamp("2010-05-31")
    assert E.fit_cutoff(pd.Timestamp("2010-05-28"), refit="monthly") == pd.Timestamp("2010-05-31")
    assert E.fit_cutoff(pd.Timestamp("2010-05-31")) == pd.Timestamp("2009-12-31")


def test_headline_metrics_columns():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2004-01-31", periods=120, freq="ME")
    ret = pd.DataFrame({"unmanaged|net": rng.normal(0.01, 0.05, 120), "bsc_rv126|net": rng.normal(0.01, 0.035, 120)},
                       index=idx)
    tab = RB.headline_metrics(ret, ["bsc_rv126"], ("2004-01", "2013-12"), reps=200)
    assert list(tab.columns) == ["sharpe", "sharpe_unmanaged", "ce_gain", "mdd", "mdd_unmanaged", "p_boot", "n"]
    assert tab.loc["bsc_rv126", "n"] == 120


def test_index_vol_managed_scales_to_target():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2005-01-03", periods=252 * 15)
    vol = 0.012 * np.exp(np.convolve(rng.normal(0, 0.3, len(idx)), np.ones(30) / 30, mode="same"))
    ex = pd.Series(rng.standard_normal(len(idx)) * vol + 0.0004, index=idx)
    out = RB.index_vol_managed(ex, target_ann=0.12, cap=2.0, one_way_cost=0.001)
    assert set(out.columns) >= {"index|gross", "index|net", "managed|gross", "managed|net", "managed|w"}
    m = out["managed|gross"].dropna()
    assert 0.09 < m.std() * np.sqrt(12) < 0.15


def test_drift_report_keys():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2000-01-03", periods=600)
    a = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    b = (a + rng.normal(0, 0.001, len(idx))).iloc[:-50]  # earlier release ends sooner
    rep = RB.drift_report(a, b)
    assert set(rep) == {"corr_daily", "corr_monthly", "mean_diff_ann", "te_ann", "n_days", "start", "end"}
    assert rep["n_days"] == 550 and rep["corr_daily"] > 0.99
    assert rep["end"] == str(idx[549].date())


def test_minimum_capital_holds_one_contract_of_every_stock_at_the_month_s_exposure():
    idx = pd.to_datetime(["2014-12-31", "2016-06-30"])
    counts = pd.DataFrame({"winners": [50, 40], "losers": [60, 40]}, index=idx)
    w = pd.Series([0.5, 2.0], index=idx)
    floors = {"2004-02-23": 2e5, "2015-10-30": 5e5}  # minimum contract value, rupees, from each date
    c = RB.minimum_capital(counts, w, floors)
    # equal weights: each stock gets w/n of capital, so capital >= floor * n / w for the larger leg
    assert c.loc["2014-12-31"] == pytest.approx(2e5 * 60 / 0.5)
    assert c.loc["2016-06-30"] == pytest.approx(5e5 * 40 / 2.0)
