import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vmm.evaluate import forecast as F


def _sim(T=264, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2004-01-31", periods=T, freq="ME")
    true = pd.Series(np.exp(rng.normal(np.log(0.002), 0.5, T)), index=idx)
    rv = true * rng.chisquare(21, T) / 21  # realised variance = true variance x noise
    fcs = pd.DataFrame({
        "truth": true,
        "rv126": true * np.exp(rng.normal(0, 0.4, T)),
        "noisy": true * np.exp(rng.normal(0.3, 0.8, T)),
    }, index=idx)
    return rv, fcs


def test_qlike_zero_at_truth():
    v = np.array([0.001, 0.004])
    np.testing.assert_allclose(F.qlike(v, v), 0.0, atol=1e-15)
    assert (F.qlike(v, 2 * v) > 0).all()


def test_dm_test_sign():
    rng = np.random.default_rng(1)
    d = rng.normal(-0.05, 0.1, 300)  # model A loss lower than B on average
    stat, p = F.dm_test(d, h=1)
    assert stat < 0 and p < 0.01


def test_accuracy_table_ranks_true_forecast_first():
    rv, fcs = _sim()
    acc = F.accuracy_table(rv, fcs, bench="rv126", reps=500)
    assert list(acc.columns) == ["qlike", "mse", "qlike_scaled", "log_corr", "qlike_ratio", "dm_stat", "dm_p", "mz_alpha",
                                 "mz_beta", "in_mcs"]
    assert acc.qlike.idxmin() == "truth"
    assert acc.loc["rv126", "qlike_ratio"] == pytest.approx(1.0)
    assert acc.loc["truth", "in_mcs"] and not acc.loc["noisy", "in_mcs"]


def test_mincer_zarnowitz_unbiased_truth():
    rv, fcs = _sim(T=2000, seed=3)
    a, b = F.mincer_zarnowitz(rv, fcs["truth"])
    assert b == pytest.approx(1.0, abs=0.1)


def test_link_perfect_rank():
    acc = pd.DataFrame({"qlike": [0.1, 0.2, 0.3]}, index=["a", "b", "c"])
    val = pd.DataFrame({"ce_gain": [0.03, 0.02, 0.01]}, index=["a", "b", "c"])
    out = F.accuracy_value_link(acc, val)
    assert out["spearman_rho"] == pytest.approx(-1.0)


def _vol_world(seed=0, T=400):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=T, freq="ME")
    var = pd.Series(np.exp(rng.normal(-6.0, 0.8, T)), index=idx)  # true monthly variance
    rv = var * np.exp(rng.normal(0, 0.3, T))
    fcs = pd.DataFrame({f"f{k}": var * np.exp(rng.normal(0, 0.3 * (k + 1), T)) for k in range(6)}, index=idx)
    base = pd.Series(np.sqrt(var) * rng.normal(0.3, 1.0, T), index=idx)  # same Sharpe ratio in every month
    net = fcs.apply(lambda f: base * 0.04 / np.sqrt(f))
    return rv, fcs, net


def test_scaled_qlike_ignores_a_constant_bias():
    rv, fcs, _ = _vol_world()
    f = fcs[["f0"]].assign(f0x2=2.0 * fcs["f0"])
    acc = F.accuracy_table(rv, f, bench="f0", reps=199)
    assert acc.loc["f0x2", "qlike"] != pytest.approx(acc.loc["f0", "qlike"])
    assert acc.loc["f0x2", "qlike_scaled"] == pytest.approx(acc.loc["f0", "qlike_scaled"])
    assert acc.loc["f0", "log_corr"] == pytest.approx(np.corrcoef(np.log(rv), np.log(fcs["f0"]))[0, 1])


def test_accuracy_value_link_with_bootstrap_interval():
    rv, fcs, net = _vol_world(1)
    link = F.accuracy_value_boot(rv, fcs, net, reps=299, seed=0)
    sq = [F.qlike_scaled(rv, fcs[c]) for c in fcs]
    sr = [net[c].mean() / net[c].std() for c in fcs]
    assert link["rho_qlike_scaled"] == pytest.approx(stats.spearmanr(sq, sr)[0])
    assert link["rho_qlike_scaled"] < -0.6  # more accurate forecasts give higher Sharpe ratios here
    lo, hi = link["ci_qlike_scaled"]
    assert lo <= link["rho_qlike_scaled"] <= hi and lo < hi
    assert link["n_forecasters"] == 6
