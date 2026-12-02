import numpy as np
import pandas as pd
import pytest

from vmm import recipes as R
from vmm.data.iima import to_monthly
from vmm.realtime import assert_realtime
from vmm.variance import downside_vol_monthly


def _r(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=n)
    vol = 0.01 * np.exp(np.convolve(rng.normal(0, 0.2, n), np.ones(30) / 30, mode="same"))
    return pd.Series(rng.standard_normal(n) * vol + 0.0003, index=idx)


def test_bsc_formula():
    w = R.bsc_weights(pd.Series([0.0021], index=[pd.Timestamp("2020-01-31")]), target_ann=0.12, cap=2.0)
    assert w.iloc[0] == pytest.approx(0.12 / np.sqrt(0.0252), rel=1e-12)
    assert w.iloc[0] == pytest.approx(0.7559, abs=1e-4)


def test_bsc_cap():
    w = R.bsc_weights(pd.Series([1e-6]), cap=2.0)
    assert w.iloc[0] == 2.0


def test_bsc_zero_forecast_finite():
    w = R.bsc_weights(pd.Series([0.0, np.nan]), cap=2.0)
    assert w.iloc[0] == 2.0 and np.isnan(w.iloc[1])


def test_bsc_uncapped():
    w = R.bsc_weights(pd.Series([1e-6]), cap=None)
    assert w.iloc[0] > 2.0


def test_mm_realtime_uses_past_constant():
    r = _r()
    m = to_monthly(r)
    w1 = R.mm_weights(r, m, realtime=True, cap=None)
    t = w1.index[100]
    r2 = r.copy()
    r2.loc[t.to_period("M").start_time:t] *= 3.0  # change month t's daily returns
    w2 = R.mm_weights(r2, to_monthly(r2), realtime=True, cap=None)
    assert w2.loc[t] == pytest.approx(w1.loc[t], rel=1e-12)


def test_mm_full_sample_flagged_and_matches_vol():
    r = _r()
    m = to_monthly(r)
    w = R.mm_weights(r, m, realtime=False, cap=None)
    assert w.attrs.get("upper_bound") is True
    managed = (w * m).dropna()
    assert managed.std() == pytest.approx(m.reindex(managed.index).std(), rel=1e-6)


def test_wang_yan_uses_pooled_downside_after_short_month():
    r = _r()
    m = to_monthly(r)
    dv = downside_vol_monthly(r)
    w = R.wang_yan_weights(r, m, target_ann=0.12, cap=None)
    t = w.index[50]
    prev = dv.index[dv.index < t][-1]
    c = (w.loc[t] * dv.loc[prev])
    t2 = w.index[51]
    assert w.loc[t2] * dv.loc[t] == pytest.approx(c, rel=0.05)  # same scale constant up to recalibration drift


def test_semivol_targets_vol():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2000-01-03", periods=21 * 260)
    r = pd.Series(rng.normal(0.0002, 0.01, len(idx)), index=idx)
    m = to_monthly(r)
    w = R.semivol_weights(r, m, target_ann=0.12, cap=None)
    managed = (w * m).dropna().iloc[-200:]
    assert managed.std() * np.sqrt(12) == pytest.approx(0.12, rel=0.10)


def test_recipes_are_realtime():
    r = _r()
    fns = [
        lambda x: R.mm_weights(x, to_monthly(x), realtime=True, cap=2.0),
        lambda x: R.wang_yan_weights(x, to_monthly(x), target_ann=0.12, cap=2.0),
        lambda x: R.semivol_weights(x, to_monthly(x), target_ann=0.12, cap=2.0),
    ]
    for fn in fns:
        assert_realtime(fn, r, n_checks=8)
