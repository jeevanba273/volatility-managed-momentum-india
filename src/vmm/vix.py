"""India VIX as a forecaster of momentum's variance and as a conditioning signal."""
from __future__ import annotations

import numpy as np
import pandas as pd

from vmm.forecasters import Forecaster
from vmm.forecasters.econometric import fit_cutoff
from vmm.variance import at_month_ends, next_month_label, realised_variance_monthly


def vix_forecaster(vix_daily: pd.Series, min_months: int = 18) -> Forecaster:
    """log RV_t = a + b log(VIX_{t-1}^2 / 12 / 100^2) + e, fitted each January on months to 31 December, and
    converted back to a variance with Duan's (1983) smearing estimate, the mean of exp(e) over the fitting months,
    which does not assume normal errors (as the LightGBM forecaster)."""
    vme = at_month_ends(vix_daily)
    z_all = np.log((vme / 100.0) ** 2 / 12.0)
    z_all.index = [next_month_label(t) for t in z_all.index]  # VIX at end of t-1 labelled t

    def f(r: pd.Series) -> pd.Series:
        x = r.dropna()
        rv = realised_variance_monthly(x)
        last = next_month_label(x.index[-1])
        z = z_all[z_all.index <= last]
        fits, out = {}, {}
        for t in z.index:
            origin = (t.to_period("M") - 1).to_timestamp(how="end").normalize()
            cut = fit_cutoff(origin)
            if cut not in fits:
                D = pd.concat([np.log(rv).rename("y"), z.rename("z")], axis=1).dropna()
                D = D[D.index <= cut]
                if len(D) < min_months:
                    continue
                A = np.column_stack([np.ones(len(D)), D.z.to_numpy()])
                coef, *_ = np.linalg.lstsq(A, D.y.to_numpy(), rcond=None)
                resid = D.y.to_numpy() - A @ coef
                fits[cut] = (coef, float(np.mean(np.exp(resid))))
            coef, smear = fits[cut]
            out[t] = float(np.exp(coef[0] + coef[1] * z[t]) * smear)
        return pd.Series(out, dtype=float).sort_index()
    f.__name__ = "vix"
    return f


def conditional_weights(vix_daily: pd.Series, bsc_w: pd.Series, pct: float = 0.8, min_months: int = 12) -> pd.Series:
    """Scale only when VIX at the end of t-1 is above its expanding pct-quantile (months up to t-1); else w = 1."""
    vme = at_month_ends(vix_daily)
    thr = vme.expanding(min_periods=min_months).quantile(pct)
    high = (vme > thr).where(thr.notna())
    high.index = [next_month_label(t) for t in high.index]
    h = high.reindex(bsc_w.index)
    return pd.Series(np.where(h == 1.0, bsc_w, np.where(h == 0.0, 1.0, np.nan)), index=bsc_w.index)
