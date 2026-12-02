import numpy as np
import pandas as pd
import pytest

from vmm import crash, vix
from vmm.realtime import assert_realtime


def test_legs_sum_to_wml():
    idx = pd.date_range("2000-01-31", periods=5, freq="ME")
    rng = np.random.default_rng(0)
    legs = pd.DataFrame(rng.normal(0, 0.05, (5, 4)), index=idx, columns=["WB", "WS", "LB", "LS"])
    dec = crash.leg_decomposition(legs)
    wml = 0.5 * ((legs.WS - legs.LS) + (legs.WB - legs.LB))
    np.testing.assert_allclose((dec.winners + dec.losers).to_numpy(), wml.to_numpy())


def test_crash_months_quantile():
    idx = pd.date_range("2000-01-31", periods=100, freq="ME")
    s = pd.Series(np.linspace(-0.5, 0.49, 100), index=idx)
    assert list(crash.crash_months(s, q=0.02)) == list(idx[:2])


def test_drawdown_episode_detection():
    idx = pd.date_range("2000-01-31", periods=8, freq="ME")
    s = pd.Series([0.1, -0.2, -0.2, 0.1, 0.3, 0.2, -0.05, 0.01], index=idx)
    ep = crash.drawdown_episodes(s, threshold=-0.20)
    assert len(ep) == 1
    e = ep.iloc[0]
    assert e.start == idx[0] and e.trough == idx[2]
    assert e.depth == pytest.approx(0.8 * 0.8 - 1)
    assert e.end == idx[5]  # wealth 1.208 regains its previous peak (1.1) in month 6


def test_option_regression_recovers_known_betas():
    rng = np.random.default_rng(1)
    idx = pd.date_range("1990-01-31", periods=3000, freq="ME")
    m = pd.Series(rng.normal(0.005, 0.05, 3000), index=idx)
    bear = pd.Series(rng.integers(0, 2, 3000).astype(float), index=idx)
    up = (m > 0).astype(float)
    y = 0.01 - 0.005 * bear + (0.2 + bear * (-0.3 + up * 0.8)) * m + rng.normal(0, 0.01, 3000)
    out = crash.option_regression(y, m, bear)
    assert out["b_BU"] == pytest.approx(0.8, abs=0.05)
    assert out["b_B"] == pytest.approx(-0.3, abs=0.05)
    assert out["b0"] == pytest.approx(0.2, abs=0.05)


def test_episode_table_cumulative_returns():
    idx = pd.date_range("2000-01-31", periods=4, freq="ME")
    strats = pd.DataFrame({"a": [0.1, 0.1, 0.0, 0.0], "b": [0.0, -0.5, 0.0, 0.0]}, index=idx)
    ep = pd.DataFrame({"start": [idx[0]], "trough": [idx[1]], "end": [idx[3]], "depth": [-0.5]})
    tab = crash.episode_table(strats, ep)
    assert tab.loc[0, "a"] == pytest.approx(0.1)  # month after the peak to the trough: only month 2
    assert tab.loc[0, "b"] == pytest.approx(-0.5)


def test_episode_table_missing_months_are_not_zero():
    idx = pd.date_range("2000-01-31", periods=4, freq="ME")
    strats = pd.DataFrame({"a": [0.1, 0.1, 0.0, 0.0], "late": [np.nan, np.nan, 0.2, 0.1],
                           "partial": [0.0, np.nan, 0.1, 0.1]}, index=idx)
    ep = pd.DataFrame({"start": [idx[0]], "trough": [idx[1]], "end": [idx[3]], "depth": [-0.5]})
    loss = crash.episode_table(strats, ep, "loss")
    assert np.isnan(loss.loc[0, "late"])  # no return in the window: not available, not 0
    assert np.isnan(loss.loc[0, "partial"])  # window only partly covered
    rec = crash.episode_table(strats, ep, "recovery")
    assert rec.loc[0, "late"] == pytest.approx(1.2 * 1.1 - 1)

def _vix_data(n=4500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    lv = np.convolve(rng.normal(0, 1.5, n), np.ones(30) / 30, mode="same")  # log VIX sd about 0.27
    v = pd.Series(18 * np.exp(lv), index=idx)
    r = pd.Series(rng.standard_normal(n) * (v.to_numpy() / 100 / np.sqrt(252)) * 1.2, index=idx)
    return r, v


def test_vix_forecaster_realtime():
    r, v = _vix_data()
    assert_realtime(vix.vix_forecaster(v), r, n_checks=6)


def test_vix_forecaster_tracks_variance():
    r, v = _vix_data()
    fc = vix.vix_forecaster(v)(r)
    from vmm.variance import realised_variance_monthly
    D = pd.concat([fc.rename("f"), realised_variance_monthly(r).rename("rv")], axis=1).dropna()
    assert len(D) > 60
    assert np.corrcoef(np.log(D.f), np.log(D.rv))[0, 1] > 0.3


def test_conditional_weights_threshold_uses_past():
    idx = pd.bdate_range("2010-01-01", periods=600)
    v = pd.Series(np.linspace(10, 40, 600), index=idx)  # rising VIX: every month-end is a new high
    months = pd.date_range("2010-02-28", periods=26, freq="ME")
    bsc = pd.Series(0.5, index=months)
    w = vix.conditional_weights(v, bsc, pct=0.8)
    assert (w.dropna() == 0.5).all()  # VIX at t-1 above its past 80th percentile -> scaled
    v2 = pd.Series(np.linspace(40, 10, 600), index=idx)  # falling VIX: never above the past 80th percentile
    w2 = vix.conditional_weights(v2, bsc, pct=0.8)
    assert (w2.dropna() == 1.0).all()


def test_vix_forecast_is_unbiased_in_levels():
    # the log regression is converted back with a smearing factor; without it the forecasts here are about 10%
    # too low (mean rv / f = 1.10); the tolerance allows for sampling error over about 250 months
    r, v = _vix_data(n=6000, seed=3)
    fc = vix.vix_forecaster(v)(r)
    from vmm.variance import realised_variance_monthly
    D = pd.concat([fc.rename("f"), realised_variance_monthly(r).rename("rv")], axis=1).dropna()
    assert (D.rv / D.f).mean() == pytest.approx(1.0, abs=0.05)
