"""Accuracy of monthly variance forecasts and its link to economic value.

QLIKE and MSE against realised monthly variance, Diebold-Mariano tests against a benchmark forecaster (HAC with
the Harvey-Leybourne-Newbold correction), the model confidence set on QLIKE losses, and Mincer-Zarnowitz
regressions with HAC errors. Because a volatility-scaled strategy is unchanged (up to its target) when a forecast
is multiplied by a constant, accuracy is also measured free of scale: QLIKE after rescaling each forecast by its
optimal constant, and the correlation of log forecasts with log realised variance.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats

from vmm.evaluate.tests import nw_lags, resample_index


def qlike(rv, f) -> np.ndarray:
    ratio = np.asarray(rv, dtype=float) / np.asarray(f, dtype=float)
    return ratio - np.log(ratio) - 1.0


def _nw_lrv(x: np.ndarray, lags: int) -> float:
    x = x - x.mean()
    T = len(x)
    lrv = x @ x / T
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / T
    return float(lrv)


def dm_test(d, h: int = 1, hln: bool = True) -> tuple[float, float]:
    """DM test on loss differential d = loss_A - loss_B; negative statistic: A better. Two-sided p, t(T-1)."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 3 or np.all(d == 0.0):
        return 0.0, 1.0
    lrv = _nw_lrv(d, nw_lags(T, h))
    if lrv <= 1e-300:
        return math.copysign(math.inf, d.mean()), 0.0
    s = d.mean() / math.sqrt(lrv / T)
    if hln:
        s *= math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(s), float(2 * stats.t.sf(abs(s), df=T - 1))


def qlike_scaled(rv, f) -> float:
    """Mean QLIKE after multiplying the forecast by the constant that minimises it, k = mean(rv / f):
    log(mean(rv / f)) - mean(log(rv / f))."""
    r = np.asarray(rv, dtype=float) / np.asarray(f, dtype=float)
    return float(np.log(r.mean()) - np.log(r).mean())


def mincer_zarnowitz(rv: pd.Series, f: pd.Series) -> tuple[float, float]:
    """OLS of realised on forecast variance: (alpha, beta)."""
    import statsmodels.api as sm

    D = pd.concat([rv.rename("y"), f.rename("x")], axis=1).dropna()
    res = sm.OLS(D["y"], sm.add_constant(D["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags(len(D))})
    return float(res.params["const"]), float(res.params["x"])


def mcs_losses(L: pd.DataFrame, alpha: float = 0.10, reps: int = 10000, seed: int = 0) -> list[str]:
    L = L.dropna()
    m = MCS(L, size=alpha, reps=reps, block_size=math.ceil(len(L) ** (1 / 3)), method="R", seed=seed)
    m.compute()
    return [str(c) for c in m.included]


def accuracy_table(rv_m: pd.Series, fcs: pd.DataFrame, bench: str = "rv126", reps: int = 10000,
                   seed: int = 0) -> pd.DataFrame:
    """One row per forecaster on the months where every forecaster and the realised variance exist."""
    D = pd.concat([rv_m.rename("_rv"), fcs], axis=1).dropna()
    rv = D.pop("_rv")
    Q = D.apply(lambda c: pd.Series(qlike(rv, c), index=D.index))
    keep = set(mcs_losses(Q, reps=reps, seed=seed))
    rows = {}
    for name in D.columns:
        dm = dm_test((Q[name] - Q[bench]).to_numpy(), h=1) if name != bench else (0.0, 1.0)
        a, b = mincer_zarnowitz(rv, D[name])
        rows[name] = {"qlike": float(Q[name].mean()), "mse": float(((rv - D[name]) ** 2).mean()),
                      "qlike_scaled": qlike_scaled(rv, D[name]),
                      "log_corr": float(np.corrcoef(np.log(rv), np.log(D[name]))[0, 1]),
                      "qlike_ratio": float(Q[name].mean() / Q[bench].mean()), "dm_stat": dm[0], "dm_p": dm[1],
                      "mz_alpha": a, "mz_beta": b, "in_mcs": name in keep}
    return pd.DataFrame.from_dict(rows, orient="index")


def accuracy_value_link(acc: pd.DataFrame, value: pd.DataFrame, value_col: str = "ce_gain") -> dict:
    """Spearman rank correlation between forecasters' mean QLIKE and their economic value."""
    D = acc[["qlike"]].join(value[[value_col]], how="inner").dropna()
    rho, p = stats.spearmanr(D["qlike"], D[value_col])
    return {"spearman_rho": float(rho), "p": float(p), "n": int(len(D))}


def accuracy_value_boot(rv_m: pd.Series, fcs: pd.DataFrame, net: pd.DataFrame, block: int = 6, reps: int = 10000,
                        seed: int = 0, level: float = 0.90) -> dict:
    """Spearman correlation, across forecasters, between scale-free accuracy (scaled QLIKE, lower is better; log
    correlation, higher is better) and economic value (the net Sharpe ratio of the strategy scaled with that
    forecaster), with percentile intervals from a circular block bootstrap of months. `net` has one column of
    monthly net returns per forecaster, named as in `fcs`."""
    names = [c for c in fcs.columns if c in net.columns]
    D = pd.concat([rv_m.rename("_rv"), fcs[names].add_prefix("f_"), net[names].add_prefix("n_")], axis=1).dropna()
    rv = D["_rv"].to_numpy()
    F_ = D[[f"f_{n}" for n in names]].to_numpy()
    N = D[[f"n_{n}" for n in names]].to_numpy()

    def stats_(ix):
        r = rv[ix, None] / F_[ix]
        sq = np.log(r.mean(axis=0)) - np.log(r).mean(axis=0)
        lr, lf = np.log(rv[ix])[:, None], np.log(F_[ix])
        lc = (((lr - lr.mean()) * (lf - lf.mean(axis=0))).mean(axis=0)
              / (lr.std() * lf.std(axis=0)))
        sr = N[ix].mean(axis=0) / N[ix].std(axis=0, ddof=1)
        return (stats.spearmanr(sq, sr)[0], stats.spearmanr(lc, sr)[0])

    rho_q, rho_c = stats_(np.arange(len(D)))
    idx = resample_index(len(D), reps, block, "circular", np.random.default_rng(seed))
    boot = np.array([stats_(ix) for ix in idx])
    q = (1.0 - level) / 2.0
    ci = lambda x: [float(np.nanquantile(x, q)), float(np.nanquantile(x, 1.0 - q))]  # noqa: E731
    return {"rho_qlike_scaled": float(rho_q), "ci_qlike_scaled": ci(boot[:, 0]),
            "rho_log_corr": float(rho_c), "ci_log_corr": ci(boot[:, 1]),
            "n_forecasters": len(names), "months": int(len(D)), "level": level}
