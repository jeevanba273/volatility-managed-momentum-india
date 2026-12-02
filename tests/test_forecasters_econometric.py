import numpy as np
import pandas as pd
import pytest

from vmm.forecasters import econometric as E
from vmm.realtime import assert_realtime


def _garch_like(n=2200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2003-01-01", periods=n)
    h, r = 1e-4, np.empty(n)
    for i in range(n):
        z = rng.standard_normal()
        r[i] = np.sqrt(h) * z
        h = 2e-6 + 0.08 * r[i] ** 2 + 0.05 * (r[i] < 0) * r[i] ** 2 + 0.85 * h
    return pd.Series(r, index=idx)


def test_fit_cutoff_is_last_december():
    assert E.fit_cutoff(pd.Timestamp("2010-05-31")) == pd.Timestamp("2009-12-31")
    assert E.fit_cutoff(pd.Timestamp("2010-12-31")) == pd.Timestamp("2010-12-31")
    assert E.fit_cutoff(pd.Timestamp("2010-01-29")) == pd.Timestamp("2009-12-31")


def test_garch_positive_finite_forecasts():
    fc = E.gjr_garch(min_train_days=1000)(_garch_like())
    assert len(fc) > 30 and np.isfinite(fc).all() and (fc > 0).all()


def test_garch_realtime():
    assert_realtime(E.gjr_garch(min_train_days=1000), _garch_like(), n_checks=4)


def test_har_recovers_persistence():
    r = _garch_like(3000, seed=1)
    X, y = E.har_design(r, horizon=21)
    beta, s2 = E.fit_ols(X.dropna().join(y, how="inner").dropna().iloc[:, :-1],
                         X.dropna().join(y, how="inner").dropna().iloc[:, -1])
    assert beta["log_m22"] > 0 and s2 > 0


def test_har_targets_end_before_cutoff():
    r = _garch_like(1500)
    X, y = E.har_design(r, horizon=21)
    rows = E.training_rows(X, y, cutoff=pd.Timestamp("2007-12-31"), horizon=21, index=r.index)
    # the last training row's 21-day target window must end on or before the cutoff
    last = rows.index.max()
    pos = r.index.get_loc(last)
    assert r.index[pos + 21] <= pd.Timestamp("2007-12-31")


def test_har_realtime():
    assert_realtime(E.har(min_train_days=1000), _garch_like(), n_checks=6)


def test_semivar_har_realtime():
    assert_realtime(E.semivar_har(min_train_days=1000), _garch_like(), n_checks=6)


def test_har_forecast_scale_matches_realised():
    r = _garch_like(3000, seed=2)
    fc = E.har(min_train_days=1000)(r)
    from vmm.variance import realised_variance_monthly
    rv = realised_variance_monthly(r).reindex(fc.index).dropna()
    ratio = fc.reindex(rv.index).mean() / rv.mean()
    assert 0.7 < ratio < 1.4
