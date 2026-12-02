"""Volatility-management recipes: monthly weights w_t for month t, using data up to month-end t-1.

Barroso and Santa-Clara (2015): w = target / forecast volatility.
Moreira and Muir (2017): w = c / previous month's realised variance.
Wang and Yan (2021): w = c / previous month's downside volatility.
Semi-volatility targeting: w = c / downside semi-volatility over the last 126 days.
For the last three, c is set in real time from past data (MM: managed volatility equals unmanaged volatility;
Wang-Yan and semi-volatility: managed volatility equals the target).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vmm.variance import as_forecast, downside_vol_monthly, next_month_label, realised_variance_monthly

VAR_FLOOR = 1e-10
MIN_MONTHS = 36


def _cap(w: pd.Series, cap: float | None) -> pd.Series:
    return w.clip(upper=cap) if cap is not None else w


def bsc_weights(var_fc: pd.Series, target_ann: float = 0.12, cap: float | None = 2.0) -> pd.Series:
    """w_t = target_ann / sqrt(12 * forecast monthly variance), floored variance, capped."""
    v = var_fc.astype(float)
    w = target_ann / np.sqrt(12.0 * np.maximum(v, VAR_FLOOR))
    return _cap(w.where(v.notna()), cap)


def _prev_month(m: pd.Series) -> pd.Series:
    """Relabel a monthly series so that month t carries month t-1's value."""
    out = m.copy()
    out.index = [next_month_label(t) for t in m.index]
    return out


def _realtime_constant(unit: pd.Series, base_m: pd.Series, target_m: float | None, min_months: int) -> pd.Series:
    """c_t from months s < t: target_m / std(unit_s), or std(base_s) / std(unit_s) when target_m is None."""
    u = unit.dropna()
    out = {}
    for t in unit.index:
        past = u[u.index < t]
        if len(past) < min_months:
            continue
        num = target_m if target_m is not None else base_m.reindex(past.index).std()
        out[t] = num / past.std()
    return pd.Series(out, dtype=float)


def mm_weights(r_daily: pd.Series, base_monthly: pd.Series, realtime: bool, cap: float | None = 2.0,
               min_months: int = MIN_MONTHS) -> pd.Series:
    """Moreira-Muir: c / RV_{t-1}. realtime=False sets c on the whole sample given (an infeasible upper bound)."""
    rv_prev = _prev_month(realised_variance_monthly(r_daily))
    unit = (base_monthly / np.maximum(rv_prev, VAR_FLOOR)).reindex(rv_prev.index)
    if realtime:
        c = _realtime_constant(unit, base_monthly, None, min_months)
        w = c / np.maximum(rv_prev.reindex(c.index), VAR_FLOOR)
        return _cap(w, cap)
    both = unit.dropna()
    c = base_monthly.reindex(both.index).std() / both.std()
    w = _cap(c / np.maximum(rv_prev, VAR_FLOOR), cap)
    w.attrs["upper_bound"] = True
    return w


def wang_yan_weights(r_daily: pd.Series, base_monthly: pd.Series, target_ann: float = 0.12,
                     cap: float | None = 2.0, min_months: int = MIN_MONTHS) -> pd.Series:
    """Wang-Yan downside-volatility scaling with a real-time constant for the target."""
    dv_prev = _prev_month(downside_vol_monthly(r_daily))
    unit = (base_monthly / np.maximum(dv_prev, np.sqrt(VAR_FLOOR))).reindex(dv_prev.index)
    c = _realtime_constant(unit, base_monthly, target_ann / np.sqrt(12.0), min_months)
    return _cap(c / np.maximum(dv_prev.reindex(c.index), np.sqrt(VAR_FLOOR)), cap)


def bear_indicator(market_monthly: pd.Series, months: int = 24) -> pd.Series:
    """1 if the cumulative market return over months t-24..t-1 is negative, else 0; labelled by month t."""
    cum = np.log1p(market_monthly).rolling(months, min_periods=months).sum()
    ind = (cum < 0).astype(float).where(cum.notna())
    return _prev_month(ind)


def dm_weight_formula(mu: pd.Series, var: pd.Series, scale: pd.Series, cap: float | None) -> pd.Series:
    """w = scale * mu / var (the 1/(2 lambda) factor is in `scale`); negative weights allowed, |w| capped."""
    w = scale * mu / np.maximum(var, VAR_FLOOR)
    return w.clip(lower=-cap, upper=cap) if cap is not None else w


def _ols(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    D = X.join(y.rename("_y"), how="inner").dropna()
    A = np.column_stack([np.ones(len(D)), D[X.columns].to_numpy()])
    coef, *_ = np.linalg.lstsq(A, D["_y"].to_numpy(), rcond=None)
    return pd.Series(coef, index=["const", *X.columns])


MIN_VOL_ROWS = 12  # months needed to fit the Daniel-Moskowitz volatility regression in real time


def dm_predict(bm: pd.Series, bv: pd.Series, z_t: float, vg_t: float, v126_t: float,
               vol_floor: float) -> tuple[float, float]:
    """Predicted mean and variance for one month. The linear volatility prediction can turn negative; it is
    floored at `vol_floor`, the lowest realised monthly volatility among the months the regression was fitted on."""
    mu = bm["const"] + bm["bear_x_mvar"] * z_t
    vol = bv["const"] + bv["vol_gjr"] * vg_t + bv["vol_126"] * v126_t
    return float(mu), float(max(vol, vol_floor, np.sqrt(VAR_FLOOR)) ** 2)


def _vol_floor(rv: pd.Series, Zv: pd.DataFrame) -> float:
    """Lowest realised volatility among the months used to fit the volatility regression."""
    return float(Zv.join(rv.rename("_y"), how="inner").dropna()["_y"].min())


def dm_weights(r_daily: pd.Series, base_monthly: pd.Series, market_daily: pd.Series, realtime: bool,
               target_ann: float = 0.19, cap: float | None = 2.0, min_months: int = MIN_MONTHS) -> pd.Series:
    """Daniel-Moskowitz (2016) dynamic weights.

    Mean: base_t on [1, I_bear(t-1) * market variance over the last 126 days]. Volatility: realised month-t
    volatility on [1, GJR-GARCH forecast volatility, 126-day volatility]. w_t = mu_t / var_t times a constant set
    so the managed volatility equals target_ann. realtime=True refits both regressions each January on months up
    to 31 December and sets the constant from past months only (a fit needs MIN_MONTHS months for the mean
    regression and MIN_VOL_ROWS for the volatility regression); realtime=False uses the whole sample (upper bound).
    """
    from vmm.data.iima import to_monthly
    from vmm.forecasters.econometric import fit_cutoff, gjr_garch
    from vmm.forecasters.simple import rolling_rv

    x = r_daily.dropna()
    mk = market_daily.dropna()
    bear = bear_indicator(to_monthly(mk), 24)
    mvar = as_forecast(mk.rolling(126, min_periods=126).var())
    z = (bear * mvar).rename("bear_x_mvar")
    vg = np.sqrt(gjr_garch()(x)).rename("vol_gjr")
    v126 = np.sqrt(rolling_rv(126)(x)).rename("vol_126")
    rv = np.sqrt(realised_variance_monthly(x))
    Zm = z.to_frame()
    Zv = pd.concat([vg, v126], axis=1)
    labels = Zm.join(Zv, how="inner").dropna().index  # months with every regressor known at t-1
    target_m = target_ann / np.sqrt(12.0)

    def predict(t: pd.Timestamp, bm: pd.Series, bv: pd.Series, floor: float) -> tuple[float, float]:
        return dm_predict(bm, bv, z.loc[t], vg.loc[t], v126.loc[t], floor)

    if not realtime:
        bm, bv = _ols(base_monthly, Zm), _ols(rv, Zv)
        floor = _vol_floor(rv, Zv)
        mu, var = zip(*(predict(t, bm, bv, floor) for t in labels))
        mu, var = pd.Series(mu, index=labels), pd.Series(var, index=labels)
        unit = (mu / var * base_monthly.reindex(labels)).dropna()
        scale = pd.Series(target_m / unit.std(), index=labels)
        w = dm_weight_formula(mu, var, scale, cap)
        w.attrs["upper_bound"] = True
        return w

    fits: dict = {}
    mu_d, var_d = {}, {}
    for t in labels:
        origin = (t.to_period("M") - 1).to_timestamp(how="end").normalize()
        cut = fit_cutoff(origin)
        if cut not in fits:
            past_m = base_monthly[base_monthly.index <= cut]
            past_rv = rv[rv.index <= cut]
            if Zm.join(past_m.rename("_y"), how="inner").dropna().shape[0] < min_months:
                continue
            if Zv.join(past_rv.rename("_y"), how="inner").dropna().shape[0] < MIN_VOL_ROWS:
                continue  # no volatility regression yet (GJR forecasts need 1,000 days of the series)
            fits[cut] = (_ols(past_m, Zm), _ols(past_rv, Zv), _vol_floor(past_rv, Zv))
        mu_d[t], var_d[t] = predict(t, *fits[cut])
    mu, var = pd.Series(mu_d, dtype=float), pd.Series(var_d, dtype=float)
    unit = (mu / var * base_monthly.reindex(mu.index))
    scale = _realtime_constant(unit, base_monthly, target_m, min_months)
    return dm_weight_formula(mu.reindex(scale.index), var.reindex(scale.index), scale, cap)


def mv_weights(mu: np.ndarray, S: np.ndarray, gamma: float, lev_cap: float) -> np.ndarray:
    """Mean-variance weights (1/gamma) S^-1 mu, scaled down if gross exposure exceeds lev_cap."""
    x = np.linalg.solve(S, mu) / gamma
    g = np.abs(x).sum()
    return x * (lev_cap / g) if g > lev_cap else x


def cowy_weights(unmanaged_m: pd.Series, managed_m: pd.Series, gamma: float = 5.0, min_train: int = 120,
                 lev_cap: float = 5.0) -> pd.DataFrame:
    """Cederburg et al. (2020) real-time weights on [unmanaged, managed] from an expanding window of past months."""
    D = pd.concat([unmanaged_m.rename("f"), managed_m.rename("m")], axis=1).dropna()
    rows = {}
    for i in range(min_train, len(D)):
        past = D.iloc[:i]
        rows[D.index[i]] = mv_weights(past.mean().to_numpy(), past.cov().to_numpy(), gamma, lev_cap)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["x_f", "x_m"])


def cowy_combination(unmanaged_m: pd.Series, managed_m: pd.Series, gamma: float = 5.0, min_train: int = 120,
                     lev_cap: float = 5.0) -> tuple[pd.Series, pd.Series]:
    """Real-time combination of unmanaged and managed portfolios, and the real-time unmanaged-only optimum."""
    W = cowy_weights(unmanaged_m, managed_m, gamma, min_train, lev_cap)
    f, m = unmanaged_m.reindex(W.index), managed_m.reindex(W.index)
    combo = W.x_f * f + W.x_m * m
    D = unmanaged_m.dropna()
    xf = {}
    for t in W.index:
        past = D[D.index < t]
        xf[t] = float(np.clip(past.mean() / (gamma * past.var()), -lev_cap, lev_cap))
    uopt = pd.Series(xf) * f
    return combo, uopt


def cowy_exposures(unmanaged_m: pd.Series, managed_m: pd.Series, w_managed: pd.Series, gamma: float = 5.0,
                   min_train: int = 120, lev_cap: float = 5.0) -> pd.DataFrame:
    """Net factor exposure of the Cederburg et al. combination, e = x_f + x_m * w, and of the real-time
    unmanaged-only optimum, x_f alone. Both are chosen from past months only."""
    W = cowy_weights(unmanaged_m, managed_m, gamma, min_train, lev_cap)
    e = W.x_f + W.x_m * w_managed.reindex(W.index)
    D = unmanaged_m.dropna()
    xf = {t: float(np.clip(D[D.index < t].mean() / (gamma * D[D.index < t].var()), -lev_cap, lev_cap))
          for t in W.index}
    return pd.DataFrame({"cowy": e, "cowy_uopt": pd.Series(xf)})


def semivol_weights(r_daily: pd.Series, base_monthly: pd.Series, target_ann: float = 0.12,
                    cap: float | None = 2.0, window: int = 126, min_months: int = MIN_MONTHS) -> pd.Series:
    """Semi-volatility targeting: c / sqrt(252 * mean(r^2 * 1{r<0}) over the last `window` days)."""
    x = r_daily.dropna()
    semi = np.sqrt(252.0 * (x.where(x < 0, 0.0) ** 2).rolling(window, min_periods=window).mean())
    sv_prev = as_forecast(semi)
    unit = (base_monthly / np.maximum(sv_prev, np.sqrt(VAR_FLOOR))).reindex(sv_prev.index)
    c = _realtime_constant(unit, base_monthly, target_ann / np.sqrt(12.0), min_months)
    return _cap(c / np.maximum(sv_prev.reindex(c.index), np.sqrt(VAR_FLOOR)), cap)
