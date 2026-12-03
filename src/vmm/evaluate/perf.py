"""Performance measures for monthly excess returns."""
from __future__ import annotations

import numpy as np
import pandas as pd


def perf_table(ex: pd.Series, gamma: float = 5.0) -> dict:
    """Annualised mean, volatility, Sharpe and Sortino ratios, mean-variance certainty equivalent, skewness,
    excess kurtosis, worst month, 5% CVaR, maximum drawdown and number of months."""
    x = ex.dropna()
    n = len(x)
    m, s = x.mean(), x.std()
    down = np.sqrt(np.mean(np.minimum(x.to_numpy(), 0.0) ** 2))
    k = max(1, int(np.ceil(0.05 * n - 1e-9)))
    wealth = (1.0 + x).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)
    return {
        "mean_ann": float(12 * m),
        "vol_ann": float(np.sqrt(12) * s),
        "sharpe": float(m / s * np.sqrt(12)) if s > 0 else np.nan,
        "sortino": float(m / down * np.sqrt(12)) if down > 0 else np.nan,
        "ce_ann": float(12 * (m - gamma / 2 * s ** 2)),
        "skew": float(x.skew()),
        "kurt": float(x.kurt()),
        "worst_month": float(x.min()),
        "cvar5": float(np.sort(x.to_numpy())[:k].mean()),
        "mdd": float((wealth / peak - 1.0).min()),
        "n": int(n),
    }


def ce_power(ex: pd.Series, rf: pd.Series, gamma: float = 5.0) -> float:
    """12 x the monthly certainty equivalent of gross returns 1 + rf + ex under power utility."""
    R = (1.0 + rf.reindex(ex.index) + ex).dropna().to_numpy()
    ce_m = np.mean(R ** (1.0 - gamma)) ** (1.0 / (1.0 - gamma)) - 1.0
    return float(12 * ce_m)


def vol_matched_exposure(managed: pd.Series, base: pd.Series, min_months: int = 36) -> pd.Series:
    """Real-time constant-exposure benchmark: in month t, the ratio of the managed strategy's volatility to the
    unmanaged one's over all months before t (NaN for the first `min_months`). Holding c_t times the unmanaged
    strategy de-leverages as much as the managed rule on average, without timing."""
    D = pd.concat([managed.rename("m"), base.rename("b")], axis=1).dropna()
    sm = D["m"].expanding(min_months).std().shift(1)
    sb = D["b"].expanding(min_months).std().shift(1)
    return (sm / sb).reindex(managed.index)


def forecast_terciles(r: pd.Series, var_fc: pd.Series, periods: int = 12) -> pd.DataFrame:
    """Months sorted into thirds by the variance forecast made at the end of the month before (both series
    labelled by the month they apply to): average forecast volatility, mean return, volatility and Sharpe ratio of
    each third, annualised."""
    D = pd.concat([r.rename("r"), var_fc.rename("v")], axis=1).dropna()
    D["t"] = pd.qcut(D["v"].rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    g = D.groupby("t")
    vol = np.sqrt(periods * D["v"]).groupby(D["t"]).mean()  # average forecast volatility of each third
    out = pd.DataFrame({"forecast_vol_ann": vol, "mean_ann": periods * g["r"].mean(),
                        "vol_ann": np.sqrt(periods) * g["r"].std(), "n": g.size()})
    out["sharpe"] = out["mean_ann"] / out["vol_ann"]
    return out


def high_third_regression(r: pd.Series, var_fc: pd.Series, lags: int = 6, periods: int = 12) -> dict:
    """Regression of monthly returns on an indicator of the third of months with the highest variance forecast,
    with Newey-West errors: the annualised difference in mean return between those months and the rest."""
    import statsmodels.api as sm

    D = pd.concat([r.rename("r"), var_fc.rename("v")], axis=1).dropna()
    third = pd.qcut(D["v"].rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    x = sm.add_constant((third == 3).astype(float).rename("high"))
    res = sm.OLS(D["r"], x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"diff_ann": float(periods * res.params["high"]), "t": float(res.tvalues["high"]), "n": int(len(D))}


def timing_gain_by_leg(w_m: pd.Series, w_c: pd.Series, winners: pd.Series, losers: pd.Series, lags: int = 6,
                       periods: int = 12) -> dict:
    """Split the return of a managed long-short book over a constant exposure, (w_m - w_c)(W - L), into the part
    earned on the winner leg, (w_m - w_c) W, and on the short loser leg, -(w_m - w_c) L. Annualised means with
    Newey-West t-statistics (a regression on a constant)."""
    import statsmodels.api as sm

    D = pd.concat([(w_m - w_c).rename("d"), winners.rename("W"), losers.rename("L")], axis=1).dropna()
    parts = {"winners": D["d"] * D["W"], "losers": -D["d"] * D["L"]}
    parts["total"] = parts["winners"] + parts["losers"]
    out = {}
    for k, s in parts.items():
        res = sm.OLS(s.to_numpy(), np.ones(len(s))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        out[k] = {"mean_ann": float(periods * s.mean()), "t": float(res.tvalues[0]), "n": int(len(s))}
    return out


def ce_gain_optimal_ci(x_m: pd.Series, x_u: pd.Series, gamma: float = 5.0, periods: int = 12, block: int = 6,
                       reps: int = 10000, seed: int = 0, level: float = 0.90) -> tuple[float, float]:
    """Percentile circular block bootstrap interval for ce_gain_optimal (months resampled jointly)."""
    from vmm.evaluate.tests import resample_index

    D = pd.concat([x_m.rename("m"), x_u.rename("u")], axis=1).dropna().to_numpy()
    idx = resample_index(len(D), reps, block, "circular", np.random.default_rng(seed))
    B = D[idx]
    sr = B.mean(axis=1) / B.std(axis=1, ddof=1)
    g = periods * (sr[:, 0] ** 2 - sr[:, 1] ** 2) / (2.0 * gamma)
    q = (1.0 - level) / 2.0
    return float(np.quantile(g, q)), float(np.quantile(g, 1.0 - q))


def ce_gain_optimal(x_m: pd.Series, x_u: pd.Series, gamma: float = 5.0, periods: int = 12) -> float:
    """Annualised certainty-equivalent gain of the managed strategy over the unmanaged one when each is held at
    its own mean-variance optimal leverage: (SR_m^2 - SR_u^2) / (2 gamma)."""
    D = pd.concat([x_m.rename("m"), x_u.rename("u")], axis=1).dropna()  # the common months only
    sr = lambda x: x.mean() / x.std()  # noqa: E731
    return float(periods * (sr(D["m"]) ** 2 - sr(D["u"]) ** 2) / (2.0 * gamma))
