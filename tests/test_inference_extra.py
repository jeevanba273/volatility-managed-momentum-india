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


def test_one_sided_bootstrap_p_matches_the_family_tests_single_rule_p():
    bench, m = _family()
    one = T.sharpe_diff_boot(m["good"], bench, reps=999, seed=1, alternative="greater")
    fam = T.sharpe_family_test(bench, m[["good"]], reps=999, seed=1)["p_individual"]["good"]
    assert one == pytest.approx(fam)
    assert one <= T.sharpe_diff_boot(m["good"], bench, reps=999, seed=1)  # both can sit at the 1/(reps+1) floor


def test_null_imposed_pair_has_equal_sharpe_ratios():
    bench, m = _family()
    a, b = T.impose_equal_sharpe(m["good"], bench)
    assert a.mean() / a.std() == pytest.approx(b.mean() / b.std())
    assert np.allclose(a - a.mean(), m["good"] - m["good"].mean())  # only the mean moves


def test_size_study_rejects_about_as_often_as_the_nominal_level_under_the_null():
    rng = np.random.default_rng(9)
    u = pd.Series(rng.normal(0.01, 0.05, 240), index=IDX)
    x = 0.8 * u + pd.Series(rng.normal(0.0, 0.02, 240), index=IDX)
    out = T.size_study(x, u, outer=60, inner=199, seed=2)
    for k in ("studentised", "basic", "one_sided"):
        assert 0.0 <= out[k]["reject_10"] <= 0.30
    for k in ("studentised", "basic"):  # two-sided rejections split by the sign of the estimated difference
        assert out[k]["reject_05_up"] + out[k]["reject_05_down"] == pytest.approx(out[k]["reject_05"])


def test_calibrated_p_is_the_share_of_null_p_values_at_or_below_the_observed_one():
    null = np.array([0.001, 0.004, 0.02, 0.03, 0.2, 0.5, 0.6, 0.7, 0.8])
    # (1 + number of null p-values <= observed) / (number of null p-values + 1)
    assert T.calibrated_p(0.02, null) == pytest.approx((1 + 3) / 10)
    assert T.calibrated_p(0.0001, null) == pytest.approx(1 / 10)
    assert T.calibrated_p(0.99, null) == pytest.approx(1.0)


def test_size_study_keeps_the_null_p_values_and_calibrates_observed_ones():
    rng = np.random.default_rng(9)
    u = pd.Series(rng.normal(0.01, 0.05, 240), index=IDX)
    x = 0.8 * u + pd.Series(rng.normal(0.0, 0.02, 240), index=IDX)
    out = T.size_study(x, u, outer=40, inner=99, seed=2, observed={"studentised": 0.167, "one_sided": 0.007})
    for k in ("studentised", "basic", "one_sided"):
        assert len(out[k]["null_p"]) == 40
        # the rejection rate is the share of null p-values at or below the level
        assert out[k]["reject_05"] == pytest.approx(np.mean(np.array(out[k]["null_p"]) <= 0.05))
    assert out["calibrated"]["one_sided"] == pytest.approx(T.calibrated_p(0.007, out["one_sided"]["null_p"]))
    assert out["calibrated"]["studentised"] == pytest.approx(T.calibrated_p(0.167, out["studentised"]["null_p"]))
    assert "basic" not in out["calibrated"]


def test_timing_gain_by_leg_splits_the_gain_over_constant_exposure_between_the_legs():
    rng = np.random.default_rng(5)
    win = pd.Series(rng.normal(0.01, 0.04, 240), index=IDX)
    los = pd.Series(rng.normal(0.00, 0.06, 240), index=IDX)
    w_m = pd.Series(rng.uniform(0.2, 1.8, 240), index=IDX)
    w_c = pd.Series(0.7, index=IDX)
    out = PF.timing_gain_by_leg(w_m, w_c, win, los)
    d = w_m - w_c
    assert out["winners"]["mean_ann"] == pytest.approx(12 * (d * win).mean())
    assert out["losers"]["mean_ann"] == pytest.approx(12 * (-d * los).mean())  # short leg: a rally costs
    assert out["total"]["mean_ann"] == pytest.approx(out["winners"]["mean_ann"] + out["losers"]["mean_ann"])
    for k in ("winners", "losers", "total"):
        assert np.isfinite(out[k]["t"]) and out[k]["n"] == 240
    # a managed weight that is low exactly when losers rally earns its gain on the short leg
    w_m2 = w_c - 0.5 * np.sign(los)
    out2 = PF.timing_gain_by_leg(w_m2, w_c, win * 0.0, los)
    assert out2["losers"]["mean_ann"] > 0 and out2["winners"]["mean_ann"] == pytest.approx(0.0)


def test_tail_difference_interval_brackets_the_estimate_and_signs_the_gain():
    rng = np.random.default_rng(4)
    u = pd.Series(rng.standard_t(3, 240) * 0.05, index=IDX)
    x = 0.5 * u  # same timing, half the exposure: a smaller left tail
    out = T.tail_difference(x, u, reps=499, seed=1)
    for k in ("cvar5", "worst", "mdd"):
        lo, hi = out[k]["ci"]
        assert lo <= out[k]["diff"] <= hi
    assert out["cvar5"]["diff"] > 0 and out["mdd"]["diff"] > 0  # managed minus unmanaged: less negative


def test_high_third_regression_finds_lower_returns_in_volatile_months():
    rng = np.random.default_rng(6)
    fc = pd.Series(np.tile([0.001, 0.002, 0.009], 80), index=IDX)
    r = pd.Series(np.where(fc > 0.005, -0.03, 0.02) + rng.normal(0, 0.01, 240), index=IDX)
    out = PF.high_third_regression(r, fc)
    assert out["diff_ann"] == pytest.approx(12 * (-0.03 - 0.02), abs=0.03) and out["t"] < -5


def test_ce_gain_optimal_uses_the_common_months_only():
    bench, m = _family()
    short = m["good"].copy()
    short.iloc[:24] = np.nan  # the managed series starts later
    both = pd.concat([short, bench], axis=1).dropna()
    assert PF.ce_gain_optimal(short, bench) == pytest.approx(PF.ce_gain_optimal(both.iloc[:, 0], both.iloc[:, 1]))


def test_unknown_alternative_is_rejected():
    bench, m = _family()
    with pytest.raises(ValueError):
        T.sharpe_diff_boot(m["good"], bench, reps=99, alternative="less")


def test_forecast_terciles_report_the_average_forecast_volatility():
    # two forecast levels in each third, so the mean of the volatilities differs from the root of the mean variance
    fc = pd.Series(np.tile([1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4], 40), index=IDX)
    r = pd.Series(np.random.default_rng(1).normal(0.0, 0.02, 240), index=IDX)
    tab = PF.forecast_terciles(r, fc)
    assert tab.loc[3, "forecast_vol_ann"] == pytest.approx(0.5 * (np.sqrt(12 * 5e-4) + np.sqrt(12 * 6e-4)))


def test_power_rises_with_the_true_sharpe_gap_and_gives_a_minimum_detectable_gap():
    rng = np.random.default_rng(9)
    u = pd.Series(rng.normal(0.01, 0.05, 240), index=IDX)
    x = 0.8 * u + pd.Series(rng.normal(0.0, 0.02, 240), index=IDX)
    out = T.power_study(x, u, deltas=(0.0, 1.5), outer=40, inner=99, seed=2)
    assert out["one_sided"][1.5] > out["one_sided"][0.0]
    assert set(out["studentised"]) == {0.0, 1.5}
    assert out["mde_one_sided"] is None or 0.0 < out["mde_one_sided"] <= 1.5


def test_minimum_detectable_gap_interpolates_where_power_crosses_80_percent():
    assert T.minimum_detectable({0.1: 0.2, 0.3: 0.6, 0.5: 1.0}) == pytest.approx(0.4)
    assert T.minimum_detectable({0.1: 0.2, 0.3: 0.6}) is None
