import numpy as np
import pandas as pd
import pytest

from vmm.evaluate import perf

IDX = pd.date_range("2000-01-31", periods=6, freq="ME")


def test_perf_known_series():
    ex = pd.Series([0.02, -0.01] * 3, index=IDX)
    p = perf.perf_table(ex)
    m, s = 0.005, np.std([0.02, -0.01] * 3, ddof=1)
    assert p["mean_ann"] == pytest.approx(12 * m)
    assert p["vol_ann"] == pytest.approx(np.sqrt(12) * s)
    assert p["sharpe"] == pytest.approx(m / s * np.sqrt(12))
    assert p["ce_ann"] == pytest.approx(12 * (m - 2.5 * s ** 2))
    assert p["worst_month"] == pytest.approx(-0.01)
    assert p["n"] == 6


def test_sortino_uses_downside_deviation():
    ex = pd.Series([0.02, -0.01] * 3, index=IDX)
    dd = np.sqrt(np.mean(np.minimum(ex.to_numpy(), 0) ** 2))
    assert perf.perf_table(ex)["sortino"] == pytest.approx(0.005 / dd * np.sqrt(12))


def test_mdd_known():
    ex = pd.Series([0.1, -0.5], index=IDX[:2])
    assert perf.perf_table(ex)["mdd"] == pytest.approx(-0.5)


def test_cvar5():
    idx = pd.date_range("2000-01-31", periods=40, freq="ME")
    ex = pd.Series(np.arange(40, dtype=float) / 100 - 0.2, index=idx)
    # worst 5% of 40 months = the 2 worst: -0.20 and -0.19
    assert perf.perf_table(ex)["cvar5"] == pytest.approx(-0.195)


def test_ce_power_equals_rf_for_zero_excess():
    ex = pd.Series(0.0, index=IDX)
    rf = pd.Series(0.005, index=IDX)
    assert perf.ce_power(ex, rf, gamma=5.0) == pytest.approx(12 * 0.005, rel=1e-9)


def test_ce_power_penalises_risk():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2000-01-31", periods=240, freq="ME")
    ex = pd.Series(rng.normal(0.0, 0.06, 240), index=idx)
    rf = pd.Series(0.005, index=idx)
    assert perf.ce_power(ex, rf, gamma=5.0) < 12 * 0.005
