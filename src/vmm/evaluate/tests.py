"""Statistical tests for managed versus unmanaged strategies.

Sharpe-ratio differences: Ledoit and Wolf (2008) delta method with HAC covariance, and their studentised circular
block bootstrap; Jobson-Korkie with the Memmel (2003) correction. Spanning regressions with HAC errors. Hansen's
SPA test and the model confidence set across the strategy family. The deflated Sharpe ratio of Bailey and Lopez de
Prado (2014). For SPA and MCS, returns can be standardised ex post to a common volatility so that comparing mean
returns compares Sharpe ratios.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from arch.bootstrap import MCS, SPA
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def nw_lags(T: int, h: int = 1) -> int:
    return max(h - 1, int(np.floor(4 * (T / 100) ** (2 / 9))))


def _aligned(r1, r2) -> tuple[np.ndarray, np.ndarray]:
    a = pd.concat([pd.Series(r1), pd.Series(r2)], axis=1).dropna().to_numpy()
    return a[:, 0], a[:, 1]


def _delta_se(X: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Sharpe difference and its delta-method HAC standard error; X has shape (..., T, 2)."""
    T = X.shape[-2]
    m = X.mean(axis=-2)
    g = (X ** 2).mean(axis=-2)
    s = g - m ** 2
    sr = m / np.sqrt(s)
    diff = sr[..., 0] - sr[..., 1]
    grad = np.stack([g[..., 0] / s[..., 0] ** 1.5, -g[..., 1] / s[..., 1] ** 1.5,
                     -0.5 * m[..., 0] / s[..., 0] ** 1.5, 0.5 * m[..., 1] / s[..., 1] ** 1.5], axis=-1)
    Y = np.concatenate([X - m[..., None, :], X ** 2 - g[..., None, :]], axis=-1)
    psi = np.einsum("...ti,...tj->...ij", Y, Y) / T
    for k in range(1, L + 1):
        G = np.einsum("...ti,...tj->...ij", Y[..., k:, :], Y[..., :-k, :]) / T
        psi = psi + (1 - k / (L + 1)) * (G + np.swapaxes(G, -1, -2))
    var = np.einsum("...i,...ij,...j->...", grad, psi, grad) / T
    return diff, np.sqrt(np.maximum(var, 1e-300))


def sharpe_diff_delta(r1, r2) -> tuple[float, float]:
    """Ledoit-Wolf (2008) test of equal Sharpe ratios (r1 minus r2), delta method, HAC; two-sided p."""
    a, b = _aligned(r1, r2)
    if len(a) < 3 or np.array_equal(a, b):
        return 0.0, 1.0
    d, se = _delta_se(np.column_stack([a, b]), nw_lags(len(a)))
    z = float(d / se)
    return z, float(2 * stats.norm.sf(abs(z)))


def resample_index(T: int, reps: int, block: int, method: str = "circular",
                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Time indices of `reps` bootstrap resamples of length T: circular blocks of fixed length `block`, or the
    stationary bootstrap of Politis and Romano (1994), whose blocks have geometric lengths with mean `block`."""
    rng = rng or np.random.default_rng()
    if method == "circular":
        nb = math.ceil(T / block)
        starts = rng.integers(0, T, size=(reps, nb))
        return ((starts[:, :, None] + np.arange(block)) % T).reshape(reps, nb * block)[:, :T]
    if method != "stationary":
        raise ValueError(f"unknown bootstrap {method!r}")
    new = rng.random((reps, T)) < 1.0 / block
    new[:, 0] = True
    jump = rng.integers(0, T, size=(reps, T))
    idx = np.empty((reps, T), dtype=np.int64)
    idx[:, 0] = jump[:, 0]
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], jump[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def _p_studentised(X: np.ndarray, idx: np.ndarray, L: int, alternative: str = "two-sided") -> float:
    d0, se0 = _delta_se(X, L)
    db, seb = _delta_se(X[idx], L)
    if alternative == "greater":
        hits = np.sum((db - d0) / seb >= d0 / se0)
    else:
        hits = np.sum(np.abs(db - d0) / seb >= abs(d0) / se0)
    return float((hits + 1) / (len(idx) + 1))


def sharpe_diff_boot(r1, r2, block: int = 6, reps: int = 10000, seed: int = 0, method: str = "circular",
                     alternative: str = "two-sided") -> float:
    """Ledoit-Wolf (2008) studentised block bootstrap p-value for equal Sharpe ratios (circular blocks, or the
    stationary bootstrap); alternative="greater" gives the one-sided p-value for r1 having the higher Sharpe ratio."""
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"alternative must be 'two-sided' or 'greater', not {alternative!r}")
    a, b = _aligned(r1, r2)
    if len(a) < 3 or np.array_equal(a, b):
        return 1.0
    X = np.column_stack([a, b])
    idx = resample_index(len(a), reps, block, method, np.random.default_rng(seed))
    return _p_studentised(X, idx, nw_lags(len(a)), alternative)


def impose_equal_sharpe(r1, r2) -> tuple[pd.Series, pd.Series]:
    """r1 shifted by a constant so that its Sharpe ratio equals r2's on their common months (the null of equal
    Sharpe ratios imposed on the data, keeping every other feature of both series)."""
    D = pd.concat([pd.Series(r1).rename("a"), pd.Series(r2).rename("b")], axis=1).dropna()
    a, b = D["a"], D["b"]
    return a - a.mean() + (b.mean() / b.std()) * a.std(), b


def _p_basic(X: np.ndarray, idx: np.ndarray) -> float:
    s = _sr(X)
    d0 = float(s[0] - s[1])
    sb = _sr(X[idx])
    return float((np.sum(np.abs(sb[:, 0] - sb[:, 1] - d0) >= abs(d0)) + 1) / (len(idx) + 1))


def calibrated_p(p_obs: float, null_p) -> float:
    """Double-bootstrap calibrated p-value: the share of p-values computed on pseudo-samples drawn under the null
    that are at or below the observed p-value, counting the observed sample itself."""
    null_p = np.asarray(null_p, dtype=float)
    return float((1 + np.sum(null_p <= p_obs)) / (len(null_p) + 1))


def _pseudo_sample_p(X0: np.ndarray, outer: int, inner: int, block: int, seed: int) -> tuple[dict, np.ndarray]:
    """p-values of the studentised two- and one-sided tests and of the basic test on `outer` circular block
    bootstrap pseudo-samples of the pair X0 (managed, other), each test with `inner` resamples; and the sign of
    each pseudo-sample's Sharpe-ratio difference."""
    T, L = len(X0), nw_lags(len(X0))
    rng = np.random.default_rng(seed)
    outer_idx = resample_index(T, outer, block, "circular", rng)
    p = {"studentised": [], "basic": [], "one_sided": []}
    sign = []
    for o in range(outer):
        Xo = X0[outer_idx[o]]
        idx = resample_index(T, inner, block, "circular", rng)
        d0, se0 = _delta_se(Xo, L)
        db, seb = _delta_se(Xo[idx], L)
        z = (db - d0) / seb
        p["studentised"].append(float((np.sum(np.abs(z) >= abs(d0) / se0) + 1) / (inner + 1)))
        p["one_sided"].append(float((np.sum(z >= d0 / se0) + 1) / (inner + 1)))
        p["basic"].append(_p_basic(Xo, idx))
        sign.append(np.sign(d0))
    return p, np.array(sign)


def minimum_detectable(power_by_gap: dict, level: float = 0.80) -> float | None:
    """The smallest gap at which power reaches `level`, interpolated linearly between the gaps tried; None if it
    never does."""
    gaps = sorted(power_by_gap)
    for i, g in enumerate(gaps):
        if power_by_gap[g] >= level:
            if i == 0:
                return float(g)
            g0, p0, p1 = gaps[i - 1], power_by_gap[gaps[i - 1]], power_by_gap[g]
            return float(g0 + (level - p0) / (p1 - p0) * (g - g0))
    return None


def power_study(r1, r2, deltas=(0.1, 0.2, 0.3, 0.4, 0.5), outer: int = 1000, inner: int = 999, block: int = 6,
                seed: int = 0) -> dict:
    """Rejection rates at 5% of the studentised one- and two-sided tests when the managed series (r1) has an
    annualised Sharpe ratio higher than r2's by each gap in `deltas`: the null is imposed as in size_study and r1
    is then shifted by the constant that adds the gap, keeping every other feature of the data. Also the smallest
    gap the one-sided test detects with 80% power."""
    a, b = impose_equal_sharpe(r1, r2)
    out = {"one_sided": {}, "studentised": {}}
    for d in deltas:
        ad = a + d / np.sqrt(12.0) * a.std()
        p, _ = _pseudo_sample_p(np.column_stack([ad.to_numpy(), b.to_numpy()]), outer, inner, block, seed)
        out["one_sided"][d] = float(np.mean(np.array(p["one_sided"]) <= 0.05))
        out["studentised"][d] = float(np.mean(np.array(p["studentised"]) <= 0.05))
    out["mde_one_sided"] = minimum_detectable(out["one_sided"])
    return out | {"outer": outer, "inner": inner, "block": block, "n": int(len(a))}


def size_study(r1, r2, outer: int = 500, inner: int = 999, block: int = 6, seed: int = 0,
               observed: dict | None = None) -> dict:
    """Size of the studentised (two- and one-sided) and basic bootstrap tests of equal Sharpe ratios for data like
    these: the null is imposed with impose_equal_sharpe, pseudo-samples are drawn from the null pair with the
    circular block bootstrap, and each test is run on each pseudo-sample with `inner` resamples. Returns, for each
    test, the p-values on the pseudo-samples and the share of them at or below 5% and 10%; with `observed`
    ({test: observed p-value}), also each observed p-value calibrated against that test's null p-values."""
    a, b = impose_equal_sharpe(r1, r2)
    p, sign = _pseudo_sample_p(np.column_stack([a.to_numpy(), b.to_numpy()]), outer, inner, block, seed)
    out = {}
    for k, v in p.items():
        v = np.array(v)
        out[k] = {"reject_05": float(np.mean(v <= 0.05)), "reject_10": float(np.mean(v <= 0.10)),
                  "null_p": [float(x) for x in v]}
        if k != "one_sided":  # two-sided rejections split by the sign of the estimated difference
            out[k] |= {"reject_05_up": float(np.mean((v <= 0.05) & (sign > 0))),
                       "reject_05_down": float(np.mean((v <= 0.05) & (sign <= 0)))}
    if observed:
        out["calibrated"] = {k: calibrated_p(v, p[k]) for k, v in observed.items()}
    return out | {"outer": outer, "inner": inner, "block": block}


def _tails(M: np.ndarray) -> dict:
    """Left-tail measures along the time axis (second to last): mean of the worst 5% of periods, the worst
    period and the maximum drawdown of cumulative wealth (all negative numbers)."""
    T = M.shape[-2]
    k = max(1, int(np.ceil(0.05 * T)))
    srt = np.sort(M, axis=-2)
    w = np.cumprod(1.0 + M, axis=-2)
    dd = w / np.maximum.accumulate(np.maximum(w, 1.0), axis=-2) - 1.0
    return {"cvar5": srt[..., :k, :].mean(axis=-2), "worst": srt[..., 0, :], "mdd": dd.min(axis=-2)}


def tail_difference(r1, r2, block: int = 6, reps: int = 10000, seed: int = 0, level: float = 0.90) -> dict:
    """Managed (r1) minus unmanaged (r2) expected shortfall at 5%, worst month and maximum drawdown, with
    percentile circular block bootstrap intervals (months resampled jointly). Positive means a smaller left tail."""
    a, b = _aligned(r1, r2)
    X = np.column_stack([a, b])
    t0 = _tails(X)
    idx = resample_index(len(a), reps, block, "circular", np.random.default_rng(seed))
    tb = _tails(X[idx])
    q = (1.0 - level) / 2.0
    out = {}
    for k in t0:
        d = tb[k][:, 0] - tb[k][:, 1]
        out[k] = {"diff": float(t0[k][0] - t0[k][1]), "ci": [float(np.quantile(d, q)), float(np.quantile(d, 1 - q))],
                  "share_positive": float(np.mean(d > 0))}
    return out


def sharpe_family_test(bench: pd.Series, models: pd.DataFrame, block: int = 6, reps: int = 10000,
                       seed: int = 0, method: str = "circular") -> dict:
    """Family-wise test that no model has a higher Sharpe ratio than the benchmark.

    Max-t bootstrap over the models' studentised Sharpe-ratio differences (each studentised with the Ledoit-Wolf
    delta-method HAC standard error), using common block resamples. One-sided: H1 is that some model's Sharpe ratio
    exceeds the benchmark's. Returns the family-wise p-value, one-sided bootstrap p-values for each model, and
    Romano and Wolf (2005) stepdown p-values adjusted for the whole family.
    """
    D = pd.concat([models, bench.rename("_bench")], axis=1).dropna()
    names = list(models.columns)
    X = D.to_numpy()
    T, K = X.shape[0], len(names)
    L = nw_lags(T)
    idx = resample_index(T, reps, block, method, np.random.default_rng(seed))
    t_hat, t_star = np.empty(K), np.empty((reps, K))
    for k in range(K):
        pair = X[:, [k, K]]
        d0, se0 = _delta_se(pair, L)
        db, seb = _delta_se(pair[idx], L)
        t_hat[k] = d0 / se0
        t_star[:, k] = (db - d0) / seb
    p_fw = float((np.sum(t_star.max(axis=1) >= t_hat.max()) + 1) / (reps + 1))
    p_ind = {n: float((np.sum(t_star[:, k] >= t_hat[k]) + 1) / (reps + 1)) for k, n in enumerate(names)}
    p_sd, running = {}, 0.0
    order = np.argsort(-t_hat)
    for j, k in enumerate(order):  # step down from the largest statistic, over the hypotheses not yet rejected
        rest = order[j:]
        pj = float((np.sum(t_star[:, rest].max(axis=1) >= t_hat[k]) + 1) / (reps + 1))
        running = max(running, pj)
        p_sd[names[k]] = running
    return {"p_familywise": p_fw, "best": names[int(np.argmax(t_hat))], "t_max": float(t_hat.max()),
            "p_individual": p_ind, "p_stepdown": p_sd, "t": {n: float(t_hat[k]) for k, n in enumerate(names)},
            "T": int(T), "block": block, "method": method}


def sharpe_diff_ci(r1, r2, block: int = 6, reps: int = 10000, seed: int = 0, level: float = 0.90,
                   method: str = "circular") -> tuple[float, float]:
    """Percentile bootstrap interval for the Sharpe-ratio difference (r1 minus r2, per period)."""
    a, b = _aligned(r1, r2)
    X = np.column_stack([a, b])
    idx = resample_index(len(a), reps, block, method, np.random.default_rng(seed))
    db, _ = _delta_se(X[idx], nw_lags(len(a)))
    q = (1.0 - level) / 2.0
    return float(np.quantile(db, q)), float(np.quantile(db, 1.0 - q))


def _sr(M: np.ndarray) -> np.ndarray:
    """Per-period Sharpe ratio along the time axis (second to last)."""
    return M.mean(axis=-2) / M.std(axis=-2, ddof=1)


def sharpe_ci(x, block: int = 6, reps: int = 10000, seed: int = 0, level: float = 0.90,
              periods: int = 12) -> tuple[float, float]:
    """Percentile circular block bootstrap interval for one strategy's annualised Sharpe ratio."""
    a = np.asarray(pd.Series(x).dropna(), dtype=float)[:, None]
    idx = resample_index(len(a), reps, block, "circular", np.random.default_rng(seed))
    s = _sr(a[idx])[:, 0] * np.sqrt(periods)
    q = (1.0 - level) / 2.0
    return float(np.quantile(s, q)), float(np.quantile(s, 1.0 - q))


def sharpe_zero_p(x, block: int = 6, reps: int = 10000, seed: int = 0) -> float:
    """Two-sided circular block bootstrap p-value for a zero Sharpe ratio: the share of resampled Sharpe ratios,
    centred on the estimate, at least as far from it as the estimate is from zero."""
    a = np.asarray(pd.Series(x).dropna(), dtype=float)[:, None]
    s0 = float(_sr(a)[0])
    idx = resample_index(len(a), reps, block, "circular", np.random.default_rng(seed))
    s = _sr(a[idx])[:, 0]
    return float((np.sum(np.abs(s - s0) >= abs(s0) - 1e-15) + 1) / (reps + 1))


def sharpe_diff_basic_p(r1, r2, block: int = 6, reps: int = 10000, seed: int = 0, method: str = "circular") -> float:
    """Two-sided p-value for equal Sharpe ratios from the basic (not studentised) block bootstrap of the
    difference. It does not divide by a standard error that moves with the crash months a resample contains, so it
    is symmetric where the studentised test is skewed."""
    a, b = _aligned(r1, r2)
    if np.array_equal(a, b):
        return 1.0
    X = np.column_stack([a, b])
    s = _sr(X)
    d0 = float(s[0] - s[1])
    idx = resample_index(len(a), reps, block, method, np.random.default_rng(seed))
    sb = _sr(X[idx])
    d = sb[:, 0] - sb[:, 1]
    return float((np.sum(np.abs(d - d0) >= abs(d0)) + 1) / (reps + 1))


def timing_placebo(base: pd.Series, w: pd.Series, min_shift: int = 12) -> dict:
    """Timing placebo: the Sharpe ratio of w_t * base_t against the same weights shifted circularly in time by
    min_shift to T - min_shift months, which keeps the weights' distribution and drops their timing. p is the share
    of shifts that do at least as well (with the actual weights counted as one of them)."""
    D = pd.concat([base.rename("b"), w.rename("w")], axis=1).dropna()
    b, wv = D["b"].to_numpy(), D["w"].to_numpy()
    sr = lambda x: x.mean() / x.std(ddof=1)  # noqa: E731
    actual = sr(wv * b)
    shifts = range(min_shift, len(b) - min_shift + 1)
    plac = np.array([sr(np.roll(wv, k) * b) for k in shifts])
    p = (np.sum(plac >= actual - 1e-12) + 1) / (len(plac) + 1)
    return {"actual": float(actual), "placebo_median": float(np.median(plac)), "p": float(p), "n": len(plac)}


def jk_memmel(r1, r2) -> tuple[float, float]:
    """Jobson-Korkie test with Memmel's correction (per-period Sharpe ratios); two-sided p."""
    a, b = _aligned(r1, r2)
    T = len(a)
    s1, s2 = a.mean() / a.std(ddof=1), b.mean() / b.std(ddof=1)
    rho = np.corrcoef(a, b)[0, 1]
    var = (2 - 2 * rho + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / T
    if var <= 1e-15:
        return 0.0, 1.0
    z = float((s1 - s2) / np.sqrt(var))
    return z, float(2 * stats.norm.sf(abs(z)))


def spanning_alpha(managed: pd.Series, unmanaged: pd.Series, lags: int = 6) -> dict:
    """Regression of managed on unmanaged returns with HAC errors; annualised alpha and appraisal ratio."""
    import statsmodels.api as sm

    D = pd.concat([managed.rename("y"), unmanaged.rename("x")], axis=1).dropna()
    res = sm.OLS(D["y"], sm.add_constant(D["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    alpha = float(res.params["const"])
    resid_sd = float(np.std(res.resid, ddof=2))
    return {"alpha_ann": 12 * alpha, "t": float(res.tvalues["const"]) if resid_sd > 0 else np.nan,
            "beta": float(res.params["x"]),
            "appraisal": float(alpha / resid_sd * np.sqrt(12)) if resid_sd > 0 else np.nan}


def standardise(x: pd.Series, target_ann: float) -> pd.Series:
    """Scale a return series ex post to an annualised volatility of target_ann (a testing device only)."""
    return x * target_ann / (np.sqrt(12) * x.std())


def spa(bench_ret: pd.Series, model_rets: pd.DataFrame, reps: int = 10000, seed: int = 0,
        standardise_to: float | None = 0.12) -> dict:
    """Hansen (2005) SPA test: does any model beat the benchmark? Losses are negative returns."""
    D = pd.concat([bench_ret.rename("_bench"), model_rets], axis=1).dropna()
    if standardise_to is not None:
        D = D.apply(lambda c: standardise(c, standardise_to))
    T = len(D)
    s = SPA(-D["_bench"].to_numpy(), -D.drop(columns="_bench").to_numpy(), reps=reps,
            block_size=math.ceil(T ** (1 / 3)), bootstrap="stationary", seed=seed)
    s.compute()
    pv = s.pvalues
    return {"consistent": float(pv["consistent"]), "lower": float(pv["lower"]), "upper": float(pv["upper"]), "T": T}


def mcs_utility(rets: pd.DataFrame, gamma: float = 5.0, alpha: float = 0.10, reps: int = 10000, seed: int = 0,
                standardise_to: float | None = 0.12) -> list[str]:
    """Model confidence set on mean-variance utility losses -(r - gamma/2 r^2) (range statistic)."""
    D = rets.dropna()
    if standardise_to is not None:
        D = D.apply(lambda c: standardise(c, standardise_to))
    L = -(D - gamma / 2 * D ** 2)
    m = MCS(L, size=alpha, reps=reps, block_size=math.ceil(len(L) ** (1 / 3)), method="R", seed=seed)
    m.compute()
    return [str(c) for c in m.included]


def deflated_sharpe(sr_best: float, sr_trials: np.ndarray, T: int, skew: float, kurt: float) -> float:
    """Bailey and Lopez de Prado (2014): probability that the best Sharpe ratio exceeds the expected maximum of
    N trials under the null. Sharpe ratios per period; kurt is raw kurtosis (3 for Normal returns)."""
    sr_trials = np.asarray(sr_trials, dtype=float)
    N = len(sr_trials)
    sd = np.sqrt(np.var(sr_trials, ddof=1))
    sr0 = sd * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / N) + EULER_GAMMA * stats.norm.ppf(1 - 1 / (N * np.e)))
    denom = np.sqrt(1 - skew * sr_best + (kurt - 1) / 4 * sr_best ** 2)
    return float(stats.norm.cdf((sr_best - sr0) * np.sqrt(T - 1) / denom))
