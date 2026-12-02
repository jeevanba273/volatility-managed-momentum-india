import numpy as np
import pandas as pd
import pytest

from vmm.evaluate import tests as S


def _pair(T=264, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.008, 0.05, T)
    b = 0.8 * a + rng.normal(shift, 0.02, T)
    idx = pd.date_range("2004-01-31", periods=T, freq="ME")
    return pd.Series(a, index=idx), pd.Series(b, index=idx)


def test_sharpe_tests_identical_series_p1():
    a, _ = _pair()
    assert S.sharpe_diff_delta(a, a) == (0.0, 1.0)
    assert S.sharpe_diff_boot(a, a, reps=200) == 1.0
    assert S.jk_memmel(a, a)[1] == pytest.approx(1.0)


def test_sharpe_diff_delta_detects_large_difference():
    a, b = _pair(T=600, shift=0.01)
    z, p = S.sharpe_diff_delta(b, a)
    assert z > 0 and p < 0.01


def test_jk_memmel_symmetric():
    a, b = _pair()
    z1, p1 = S.jk_memmel(a, b)
    z2, p2 = S.jk_memmel(b, a)
    assert z1 == pytest.approx(-z2) and p1 == pytest.approx(p2)


@pytest.mark.slow
def test_boot_size_under_null():
    rej = 0
    for s in range(60):
        rng = np.random.default_rng(100 + s)
        idx = pd.date_range("2004-01-31", periods=240, freq="ME")
        x = pd.Series(rng.normal(0.005, 0.04, 240), index=idx)
        y = pd.Series(rng.normal(0.005, 0.04, 240), index=idx)
        rej += S.sharpe_diff_boot(x, y, reps=300, seed=s) < 0.05
    assert 0.0 <= rej / 60 <= 0.12


def test_spanning_alpha_zero_when_managed_equals_scaled_unmanaged():
    a, _ = _pair()
    out = S.spanning_alpha(1.7 * a, a)
    assert out["alpha_ann"] == pytest.approx(0.0, abs=1e-12)
    assert out["beta"] == pytest.approx(1.7)


def test_spanning_alpha_positive_with_added_return():
    a, _ = _pair()
    out = S.spanning_alpha(a + 0.002, a)
    assert out["alpha_ann"] == pytest.approx(0.024, rel=1e-9)


def test_deflated_sharpe_matches_reference():
    # Bailey and Lopez de Prado (2014), numerical example: annualised SR 2.5 on 5 years of daily data (T = 1250),
    # trials' SR variance 0.5 (annualised), skewness -3, kurtosis 10 -> "only a 90% chance"; N = 46 -> 0.9505;
    # with Normal returns (skewness 0, kurtosis 3) DSR reaches 0.95 at N = 88.
    def trials(n, var_daily):
        a = np.sqrt(var_daily * (n - 1) / n)
        return np.array([a, -a] * (n // 2))

    sr = 2.5 / np.sqrt(250)
    v = 0.5 / 250
    assert S.deflated_sharpe(sr, trials(100, v), 1250, -3.0, 10.0) == pytest.approx(0.90, abs=0.005)
    assert S.deflated_sharpe(sr, trials(46, v), 1250, -3.0, 10.0) == pytest.approx(0.9505, abs=0.0005)
    assert S.deflated_sharpe(sr, trials(88, v), 1250, 0.0, 3.0) == pytest.approx(0.95, abs=0.002)


def test_spa_runs_and_flags_better_model():
    a, b = _pair(T=300, shift=0.006)
    out = S.spa(a, pd.DataFrame({"good": b, "same": a}), reps=500, seed=0, standardise_to=None)
    assert set(out) >= {"consistent", "lower", "upper"}
    assert out["consistent"] < 0.10


def _equal_sharpe_family(T, seed, k=4, rho=0.9):
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 1, T)
    idx = pd.date_range("2004-01-31", periods=T, freq="ME")
    bench = pd.Series(0.15 * 0.05 + 0.05 * common, index=idx)
    models = {}
    for j in range(k):
        e = rho * common + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, T)
        sd = 0.03 + 0.01 * j
        models[f"m{j}"] = 0.15 * sd + sd * e  # same true Sharpe ratio (0.15 per month) as the benchmark
    return bench, pd.DataFrame(models, index=idx)


@pytest.mark.slow
def test_family_sharpe_test_size_under_null():
    rej = 0
    for s in range(40):
        b, M = _equal_sharpe_family(264, 200 + s)
        rej += S.sharpe_family_test(b, M, reps=300, seed=s)["p_familywise"] < 0.05
    assert rej / 40 <= 0.125


def test_family_sharpe_test_detects_better_model():
    b, M = _equal_sharpe_family(600, 7)
    M["good"] = M["m0"] + 0.02  # much higher Sharpe ratio
    out = S.sharpe_family_test(b, M, reps=500, seed=0)
    assert out["p_familywise"] < 0.05
    assert out["p_individual"]["good"] < 0.05


def test_standardise_ex_post():
    a, _ = _pair()
    z = S.standardise(a, 0.12)
    assert z.std() * np.sqrt(12) == pytest.approx(0.12)


def test_mcs_utility_returns_names():
    a, b = _pair(T=240, shift=0.003)
    keep = S.mcs_utility(pd.DataFrame({"a": a, "b": b}), reps=300)
    assert set(keep) <= {"a", "b"} and len(keep) >= 1
