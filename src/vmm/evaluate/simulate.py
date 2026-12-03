"""A model-based check of the Sharpe-ratio tests: daily returns are simulated from a GJR-GARCH(1,1) model with
Student-t errors fitted to the unmanaged series, the headline Barroso--Santa-Clara rule is applied to each simulated
path, the null of equal Sharpe ratios is imposed in population with a constant shift of the managed series, and the
tests are run on each simulated sample. Unlike the bootstrap size study, the pseudo-samples here do not reuse the
observed months."""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch.univariate import StudentsT, arch_model

from vmm.evaluate.tests import _delta_se, _p_studentised, nw_lags, resample_index


def bsc_pair(daily, days: int = 21, window: int = 126, target: float = 0.12, cap: float = 2.0
             ) -> tuple[np.ndarray, np.ndarray]:
    """Monthly unmanaged and Barroso--Santa-Clara managed returns from a daily return path cut into months of
    `days` days: each month after the first `window` days is compounded from its daily returns, and its exposure
    is the target over the annualised volatility of the previous `window` daily returns, capped."""
    r = np.asarray(daily, dtype=float)
    n = (len(r) - window) // days
    u, m = np.empty(n), np.empty(n)
    for k in range(n):
        s = window + k * days
        vol = np.sqrt(252.0 * np.mean(r[s - window:s] ** 2))
        u[k] = np.prod(1.0 + r[s:s + days]) - 1.0
        m[k] = min(target / vol, cap) * u[k]
    return u, m


def equal_sharpe_shift(u, m) -> float:
    """The constant that, added to the managed returns, makes their Sharpe ratio equal the unmanaged one."""
    u, m = np.asarray(u, dtype=float), np.asarray(m, dtype=float)
    return float(u.mean() / u.std() * m.std() - m.mean())


def garch_null_size(daily: pd.Series, n_months: int, sims: int = 500, inner: int = 999, block: int = 6,
                    long_months: int = 20000, seed: int = 0) -> dict:
    """Rejection rates of the studentised two- and one-sided tests of equal Sharpe ratios (managed against
    unmanaged) in samples of `n_months` simulated from a GJR-GARCH(1,1)-t model of `daily`, with the null imposed
    by a shift of the managed series estimated on one simulated path of `long_months` months."""
    rng = np.random.default_rng(seed)
    y = pd.Series(daily).dropna().to_numpy() * 100.0
    fit = arch_model(y, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
    model = arch_model(None, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t")
    model.distribution = StudentsT(seed=rng)  # seeded, so that the simulation can be reproduced

    def path(months: int) -> np.ndarray:
        return model.simulate(fit.params, 126 + 21 * months, burn=500)["data"].to_numpy() / 100.0

    shift = equal_sharpe_shift(*bsc_pair(path(long_months)))
    p2, p1, sign = [], [], []
    for _ in range(sims):
        u, m = bsc_pair(path(n_months))
        X = np.column_stack([m + shift, u])
        idx = resample_index(len(X), inner, block, "circular", rng)
        L = nw_lags(len(X))
        p2.append(_p_studentised(X, idx, L, "two-sided"))
        p1.append(_p_studentised(X, idx, L, "greater"))
        sign.append(np.sign(_delta_se(X, L)[0]))
    p2, p1, sign = np.array(p2), np.array(p1), np.array(sign)
    return {"two_sided": {"reject_05": float(np.mean(p2 <= 0.05)), "reject_10": float(np.mean(p2 <= 0.10)),
                          "reject_05_up": float(np.mean((p2 <= 0.05) & (sign > 0))),
                          "reject_05_down": float(np.mean((p2 <= 0.05) & (sign <= 0)))},
            "one_sided": {"reject_05": float(np.mean(p1 <= 0.05)), "reject_10": float(np.mean(p1 <= 0.10))},
            "shift_monthly": shift, "sims": sims, "inner": inner, "n_months": n_months,
            "params": {k: float(v) for k, v in fit.params.items()}}
