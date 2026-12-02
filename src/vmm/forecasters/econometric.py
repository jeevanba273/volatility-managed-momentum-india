"""GJR-GARCH, HAR and semivariance-HAR forecasters of next-month realised variance.

Parameters are re-estimated once a year on an expanding window: a forecast made at month-end t-1 uses parameters
fitted on data up to 31 December of the most recent year ending on or before t-1 (refit each January), and the
state (GARCH filter, HAR regressors) is updated with all data up to t-1.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from vmm.forecasters import Forecaster
from vmm.variance import month_ends, next_month_label

HORIZON = 21
FLOOR = 1e-10


def fit_cutoff(origin: pd.Timestamp, refit: str = "annual") -> pd.Timestamp:
    """Last date of the data used to fit parameters for a forecast made at `origin`.

    annual: 31 December of the latest year ending on or before the origin's month (refit each January);
    monthly: the calendar month-end of the origin (refit every month, a robustness check).
    """
    if refit == "monthly":
        return origin.to_period("M").to_timestamp(how="end").normalize()
    year = origin.year if origin.month == 12 else origin.year - 1
    return pd.Timestamp(year=year, month=12, day=31)


def gjr_garch(min_train_days: int = 1000, refit: str = "annual") -> Forecaster:
    """GJR-GARCH(1,1), constant mean, Student-t errors; sum of the 21 daily variance forecasts."""
    def f(r: pd.Series) -> pd.Series:
        x = 100.0 * r.dropna()
        params: dict[pd.Timestamp, pd.Series] = {}
        out = {}
        for me in month_ends(x.index):
            cut = fit_cutoff(me, refit)
            train = x.loc[:cut]
            if len(train) < min_train_days:
                continue
            if cut not in params:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = arch_model(train, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
                params[cut] = res.params
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fixed = arch_model(x.loc[:me], mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fix(params[cut])
                var = fixed.forecast(horizon=HORIZON, reindex=False).variance.iloc[-1].sum()
            out[next_month_label(me)] = float(var) / 1e4
        return pd.Series(out, dtype=float).sort_index()
    f.__name__ = "gjr"
    return f


def _logmean(s: pd.Series, w: int) -> pd.Series:
    return np.log(np.maximum(s.rolling(w, min_periods=w).mean(), FLOOR))


def har_design(r: pd.Series, horizon: int = HORIZON, semivar: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Daily HAR regressors (logs of mean squared returns) and the log of the next-`horizon`-day sum of r^2."""
    x = r.dropna()
    r2 = x ** 2
    feats = {}
    if semivar:
        pos, neg = r2.where(x > 0, 0.0), r2.where(x < 0, 0.0)
        for w in (1, 5, 22):
            feats[f"log_p{w}"] = _logmean(pos, w)
            feats[f"log_n{w}"] = _logmean(neg, w)
        feats["log_m126"] = _logmean(r2, 126)
    else:
        for w, name in ((1, "log_d1"), (5, "log_w5"), (22, "log_m22"), (126, "log_m126")):
            feats[name] = _logmean(r2, w)
    fwd = r2[::-1].rolling(horizon, min_periods=horizon).sum()[::-1].shift(-1)
    y = np.log(np.maximum(fwd, FLOOR)).rename("target")
    return pd.DataFrame(feats), y


def training_rows(X: pd.DataFrame, y: pd.Series, cutoff: pd.Timestamp, horizon: int,
                  index: pd.DatetimeIndex) -> pd.DataFrame:
    """Rows whose regressors and whole target window are observed on or before the cutoff."""
    D = X.join(y, how="inner").dropna()
    pos = pd.Series(np.arange(len(index)), index=index).reindex(D.index) + horizon
    inside = pos < len(index)
    end = pd.Series(pd.NaT, index=D.index, dtype="datetime64[ns]")
    end[inside] = index[pos[inside].astype(int).to_numpy()]
    return D[inside & (end <= cutoff)]


def fit_ols(X: pd.DataFrame, y: pd.Series) -> tuple[pd.Series, float]:
    """OLS with a constant; returns coefficients (incl. 'const') and the residual variance."""
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    coef, *_ = np.linalg.lstsq(A, y.to_numpy(), rcond=None)
    resid = y.to_numpy() - A @ coef
    s2 = float(resid @ resid / max(len(y) - A.shape[1], 1))
    return pd.Series(coef, index=["const", *X.columns]), s2


def _har_forecaster(semivar: bool, min_train_days: int, name: str, refit: str = "annual") -> Forecaster:
    def f(r: pd.Series) -> pd.Series:
        x = r.dropna()
        X, y = har_design(x, HORIZON, semivar)
        fits: dict[pd.Timestamp, tuple[pd.Series, float]] = {}
        out = {}
        for me in month_ends(x.index):
            cut = fit_cutoff(me, refit)
            if (x.index <= cut).sum() < min_train_days:
                continue
            if cut not in fits:
                D = training_rows(X, y, cut, HORIZON, x.index)
                if len(D) < 250:
                    continue
                fits[cut] = fit_ols(D.iloc[:, :-1], D.iloc[:, -1])
            beta, s2 = fits[cut]
            xr = X.loc[me]
            if xr.isna().any():
                continue
            out[next_month_label(me)] = float(np.exp(beta["const"] + xr.to_numpy() @ beta.drop("const").to_numpy()
                                                     + 0.5 * s2))
        return pd.Series(out, dtype=float).sort_index()
    f.__name__ = name
    return f


def har(min_train_days: int = 1000, refit: str = "annual") -> Forecaster:
    """Log-HAR on daily squared returns (1, 5, 22, 126-day means), lognormal bias correction."""
    return _har_forecaster(False, min_train_days, "har", refit)


def semivar_har(min_train_days: int = 1000, refit: str = "annual") -> Forecaster:
    """HAR with positive and negative semivariance components at 1, 5 and 22 days plus the 126-day mean."""
    return _har_forecaster(True, min_train_days, "shar", refit)
