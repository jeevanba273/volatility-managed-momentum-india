"""Task 5 inference additions: stepdown p-values, stationary bootstrap, Sharpe-difference interval, timing
placebo, volatility-matched static benchmark, CE at optimal leverage, break-even at zero Sharpe."""
import numpy as np
import pandas as pd
import pytest

from vmm import portfolio as P
from vmm.evaluate import perf as PF
from vmm.evaluate import tests as T

IDX = pd.date_range("2000-01-31", periods=240, freq="ME")


def _family(seed=0):
    rng = np.random.default_rng(seed)
    bench = pd.Series(rng.normal(0.005, 0.05, 240), index=IDX)
    m = pd.DataFrame({f"m{k}": bench + rng.normal(0.0, 0.01, 240) for k in range(4)}, index=IDX)
    m["good"] = bench * 0.6 + rng.normal(0.004, 0.01, 240)  # higher Sharpe than the benchmark
    return bench, m


def test_stepdown_pvalues_are_monotone_and_no_smaller_than_single_tests():
    bench, m = _family()
    out = T.sharpe_family_test(bench, m, reps=999, seed=1)
    sd, ind = out["p_stepdown"], out["p_individual"]
    order = sorted(sd, key=lambda k: -out["t"][k])
    assert all(sd[a] <= sd[b] + 1e-12 for a, b in zip(order, order[1:]))  # adjusted p rises as t falls
    assert all(sd[k] >= ind[k] - 1e-12 for k in sd)
    assert sd[order[0]] == pytest.approx(out["p_familywise"])  # first step is the max-t test
    assert order[0] == "good" and sd["good"] < 0.05


def test_stationary_resamples_have_the_requested_mean_block_length():
    rng = np.random.default_rng(0)
    idx = T.resample_index(500, 200, 8, "stationary", rng)
    assert idx.shape == (200, 500) and idx.min() >= 0 and idx.max() < 500
    runs = (np.diff(idx, axis=1) % 500 != 1).sum(axis=1) + 1  # block starts per resample
    assert 500 / runs.mean() == pytest.approx(8, rel=0.15)


def test_bootstrap_p_value_accepts_the_stationary_scheme():
    bench, m = _family(3)
    p = T.sharpe_diff_boot(m["good"], bench, block=6, reps=499, seed=0, method="stationary")
    assert 0 < p < 0.05


def test_sharpe_difference_interval_brackets_the_estimate():
    bench, m = _family(4)
    est = m["good"].mean() / m["good"].std() - bench.mean() / bench.std()
    lo, hi = T.sharpe_diff_ci(m["good"], bench, reps=999, seed=0)
    assert lo < est < hi and lo > 0


def test_timing_placebo_rewards_real_timing_only():
    rng = np.random.default_rng(5)
    vol = np.where(np.arange(240) % 24 < 12, 0.02, 0.08)
    base = pd.Series(rng.normal(0.25, 1.0, 240) * vol, index=IDX)  # same Sharpe ratio in every month
    w = pd.Series(0.04 / vol, index=IDX)  # scales down exactly when volatility is high: optimal here
    real = T.timing_placebo(base, w, min_shift=12)
    assert real["p"] < 0.10 and real["actual"] > real["placebo_median"]
    flat = T.timing_placebo(base, pd.Series(1.0, index=IDX), min_shift=12)
    assert flat["p"] == pytest.approx(1.0)


def test_vol_matched_static_exposure_uses_past_months_only():
    rng = np.random.default_rng(6)
    base = pd.Series(rng.normal(0.01, 0.05, 240), index=IDX)
    managed = 0.5 * base
    c = PF.vol_matched_exposure(managed, base, min_months=36)
    assert c.iloc[:36].isna().all() and c.iloc[36:].to_numpy() == pytest.approx(0.5)
    # a later change in the managed volatility only moves the exposure after it happens
    managed2 = managed.copy()
    managed2.iloc[200:] *= 3
    c2 = PF.vol_matched_exposure(managed2, base, min_months=36)
    assert c2.iloc[200] == pytest.approx(0.5) and c2.iloc[201] > 0.5


def test_ce_gain_at_optimal_leverage():
    x_m = pd.Series([0.02, -0.01, 0.03, 0.0] * 30)
    x_u = pd.Series([0.03, -0.03, 0.04, -0.01] * 30)
    sr_m, sr_u = x_m.mean() / x_m.std(), x_u.mean() / x_u.std()
    assert PF.ce_gain_optimal(x_m, x_u, gamma=5) == pytest.approx(12 * (sr_m ** 2 - sr_u ** 2) / (2 * 5))


def test_breakeven_to_zero_sharpe():
    g = pd.Series([0.02, -0.01, 0.015, 0.005] * 30)
    tv = pd.Series(0.5, index=g.index)
    c = P.breakeven_zero_sharpe(g, tv)
    assert c == pytest.approx(g.mean() / 0.5)
    assert (g - c * tv).mean() == pytest.approx(0.0, abs=1e-12)


def test_sharpe_interval_and_test_against_zero():
    rng = np.random.default_rng(3)
    good = pd.Series(rng.normal(0.02, 0.04, 240), index=IDX)
    est = np.sqrt(12) * good.mean() / good.std()
    lo, hi = T.sharpe_ci(good, reps=999, seed=1)
    assert 0 < lo < est < hi
    assert T.sharpe_zero_p(good, reps=999, seed=1) < 0.01
    flat = pd.Series(rng.normal(0.0, 0.04, 240), index=IDX)
    assert T.sharpe_zero_p(flat - flat.mean(), reps=999, seed=1) == 1.0  # a Sharpe ratio of exactly zero


def test_basic_bootstrap_difference_test_is_symmetric_and_detects_a_gain():
    bench, m = _family()
    assert T.sharpe_diff_basic_p(bench, bench, reps=999) == 1.0
    p_ab = T.sharpe_diff_basic_p(m["good"], bench, reps=999, seed=1)
    assert p_ab == pytest.approx(T.sharpe_diff_basic_p(bench, m["good"], reps=999, seed=1))
    assert p_ab < 0.05


def test_interval_for_ce_gain_at_optimal_leverage_brackets_the_estimate():
    bench, m = _family()
    lo, hi = PF.ce_gain_optimal_ci(m["good"], bench, reps=999, seed=1)
    assert lo < PF.ce_gain_optimal(m["good"], bench) < hi


def test_forecast_terciles_sort_months_by_forecast_volatility():
    rng = np.random.default_rng(5)
    fc = pd.Series(np.repeat([0.0004, 0.0016, 0.0064], 80), index=IDX)  # monthly variance forecasts
    r = pd.Series(0.01 + np.sqrt(fc.to_numpy()) * rng.standard_normal(240), index=IDX)  # same mean, more risk
    tab = PF.forecast_terciles(r, fc)
    assert list(tab.index) == [1, 2, 3] and (tab["n"] == 80).all()
    assert tab["forecast_vol_ann"].is_monotonic_increasing and tab["vol_ann"].is_monotonic_increasing
    assert tab.loc[1, "sharpe"] > tab.loc[3, "sharpe"]
