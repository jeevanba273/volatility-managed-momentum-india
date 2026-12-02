import numpy as np
import pandas as pd
import pytest

from vmm import recipes as R
from vmm.data.iima import to_monthly
from vmm.realtime import assert_realtime


def _data(n=2600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2001-01-01", periods=n)
    mkt = pd.Series(rng.normal(0.0004, 0.012, n), index=idx)
    vol = 0.01 * np.exp(np.convolve(rng.normal(0, 0.25, n), np.ones(25) / 25, mode="same"))
    r = pd.Series(rng.standard_normal(n) * vol + 0.0004 - 0.3 * np.minimum(mkt, 0), index=idx)
    return r, mkt


def test_bear_indicator_window():
    idx = pd.date_range("2000-01-31", periods=30, freq="ME")
    m = pd.Series(0.01, index=idx)
    m.iloc[0:24] = -0.01
    b = R.bear_indicator(m, months=24)
    # month t uses months t-24..t-1: the 25th month (index 24) sees 24 negative months -> bear
    assert b.loc[idx[24]] == 1.0
    # month index 29 sees months 5..28: 19 x -1% and 5 x +1% -> cumulative still negative
    assert b.loc[idx[29]] == 1.0
    assert np.isnan(b.loc[idx[10]])  # not enough history


def test_dm_weight_formula_sign_and_cap():
    w = R.dm_weight_formula(mu=pd.Series([0.01, -0.02, -1.0]), var=pd.Series([0.0025, 0.0025, 0.0025]),
                            scale=pd.Series([0.1, 0.1, 0.1]), cap=2.0)
    assert w.iloc[0] == pytest.approx(0.1 * 0.01 / 0.0025)
    assert w.iloc[1] < 0
    assert w.iloc[2] == -2.0


def test_dm_realtime_no_future():
    r, mkt = _data()
    fn = lambda x: R.dm_weights(x, to_monthly(x), mkt, realtime=True, target_ann=0.12, cap=2.0)  # noqa: E731
    assert_realtime(fn, r, n_checks=4)


def test_dm_fullsample_flagged():
    r, mkt = _data()
    w = R.dm_weights(r, to_monthly(r), mkt, realtime=False, target_ann=0.19, cap=None)
    assert w.attrs.get("upper_bound") is True
    managed = (w * to_monthly(r)).dropna()
    assert managed.std() * np.sqrt(12) == pytest.approx(0.19, rel=1e-6)


def test_mv_weights_formula():
    mu = np.array([0.01, 0.02])
    S = np.array([[0.0025, 0.001], [0.001, 0.004]])
    x = R.mv_weights(mu, S, gamma=5.0, lev_cap=100.0)
    np.testing.assert_allclose(x, np.linalg.solve(S, mu) / 5.0)


def test_mv_weights_leverage_cap():
    x = R.mv_weights(np.array([0.05, 0.05]), np.eye(2) * 1e-4, gamma=5.0, lev_cap=5.0)
    assert np.abs(x).sum() == pytest.approx(5.0)


def test_cowy_combination_uses_past_only():
    rng = np.random.default_rng(1)
    idx = pd.date_range("1995-01-31", periods=300, freq="ME")
    f = pd.Series(rng.normal(0.01, 0.05, 300), index=idx)
    m = pd.Series(rng.normal(0.012, 0.04, 300), index=idx)
    combo, uopt = R.cowy_combination(f, m, gamma=5.0, min_train=120, lev_cap=5.0)
    t = combo.index[10]
    f2 = f.copy()
    f2.loc[t:] = 0.5  # change the present and the future
    combo2, _ = R.cowy_combination(f2, m, gamma=5.0, min_train=120, lev_cap=5.0)
    x1 = R.cowy_weights(f, m, gamma=5.0, min_train=120, lev_cap=5.0).loc[t]
    x2 = R.cowy_weights(f2, m, gamma=5.0, min_train=120, lev_cap=5.0).loc[t]
    np.testing.assert_allclose(x1, x2)
    assert combo.index[0] == idx[120] and len(uopt) == len(combo)


def test_dm_predict_floors_negative_volatility():
    bm = pd.Series({"const": 0.01, "bear_x_mvar": -2.0})
    bv = pd.Series({"const": -0.05, "vol_gjr": 0.2, "vol_126": 0.1})  # linear prediction is negative here
    mu, var = R.dm_predict(bm, bv, z_t=0.0, vg_t=0.05, v126_t=0.05, vol_floor=0.03)
    assert mu == pytest.approx(0.01)
    assert var == pytest.approx(0.03 ** 2)  # floored at the lowest training volatility, not at ~0
    _, var2 = R.dm_predict(bm, pd.Series({"const": 0.04, "vol_gjr": 0.2, "vol_126": 0.1}), z_t=0.0, vg_t=0.05, v126_t=0.05, vol_floor=0.03)
    assert var2 == pytest.approx((0.04 + 0.015) ** 2)


def test_dm_realtime_waits_for_volatility_regression_rows():
    # The strategy series starts six years after the market: the mean regression has 36 months at the end of
    # 2003, but GJR forecasts (1,000 days) only exist from 2005, so no volatility regression can be fitted yet.
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("1995-01-02", periods=4700)
    mkt = pd.Series(rng.normal(0.0004, 0.012, len(idx)), index=idx)
    vol = 0.01 * np.exp(np.convolve(rng.normal(0, 0.25, len(idx)), np.ones(25) / 25, mode="same"))
    r = pd.Series(rng.standard_normal(len(idx)) * vol + 0.0004 - 0.3 * np.minimum(mkt, 0), index=idx)
    r[r.index < "2001-01-01"] = np.nan
    base = to_monthly(r.dropna())
    w = R.dm_weights(r, base, mkt, realtime=True, target_ann=0.12, cap=2.0).dropna()
    assert len(w) > 24
    assert w.abs().median() > 0.05  # an empty volatility fit would give ~1e-8 weights for every later month
