import numpy as np
import pandas as pd
import pytest

from vmm.forecasters import ml
from vmm.realtime import assert_realtime


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2003-01-01", periods=n)
    vol = np.exp(np.convolve(rng.normal(0, 0.15, n), np.ones(20) / 20, mode="same")) * 0.01
    r = pd.Series(rng.standard_normal(n) * vol, index=idx)
    mkt = pd.Series(rng.normal(0.0003, 0.01, n), index=idx)
    vix = pd.Series(np.abs(rng.normal(20, 5, n)) + 5, index=idx).loc["2005-01-01":]
    return r, mkt, vix


@pytest.fixture(autouse=True)
def _small_trees(monkeypatch):
    monkeypatch.setitem(ml.LGBM_PARAMS, "n_estimators", 30)


def test_lgbm_positive_forecasts():
    r, mkt, vix = _data()
    fc = ml.lgbm(mkt, vix, seeds=(0,))(r)
    assert len(fc) > 20 and np.isfinite(fc).all() and (fc > 0).all()


def test_lgbm_realtime():
    r, mkt, vix = _data()
    assert_realtime(ml.lgbm(mkt, vix, seeds=(0, 1)), r, n_checks=4)


def test_lgbm_handles_missing_vix():
    r, mkt, _ = _data()
    fc = ml.lgbm(mkt, None, seeds=(0,))(r)
    assert np.isfinite(fc).all()


def test_lgbm_features_use_past_only():
    r, mkt, vix = _data()
    F = ml.lgbm_features(r, mkt, vix)
    d = F.index[600]
    r2 = r.copy()
    r2.loc[r2.index > d] = 0.5  # change the future
    F2 = ml.lgbm_features(r2, mkt, vix)
    pd.testing.assert_series_equal(F.loc[d], F2.loc[d])


def test_lognormal_sum():
    med = np.log(np.array([1e-4, 2e-4]))
    q10 = med - 1.2815515655446004 * 0.5
    q90 = med + 1.2815515655446004 * 0.5
    got = ml.lognormal_sum(med, q10, q90)
    assert got == pytest.approx(np.exp(med + 0.125).sum())


def test_chronos_proxy_is_past_five_day_mean():
    r = pd.Series([0.01, 0.02, 0.0, -0.01, 0.03, 0.02], index=pd.bdate_range("2020-01-01", periods=6))
    p = ml.chronos_proxy(r)
    assert p.iloc[-1] == pytest.approx(np.log(np.mean(np.array([0.02, 0.0, -0.01, 0.03, 0.02]) ** 2)))


@pytest.mark.gpu
def test_chronos2_realtime():
    r, _, _ = _data(1600)
    assert_realtime(ml.chronos2(context_len=512), r, n_checks=3, rtol=1e-4)


def test_chronos_device_falls_back_to_cpu(monkeypatch):
    import torch
    from vmm.forecasters import ml
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert ml.resolve_device("auto") == "cpu"
    assert ml.resolve_device("cuda") == "cpu"  # asked for a GPU that is not there
    assert ml.resolve_device("cpu") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert ml.resolve_device("auto") == "cuda"
