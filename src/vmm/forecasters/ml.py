"""LightGBM and zero-shot Chronos-2 forecasters of next-month realised variance."""
from __future__ import annotations

import numpy as np
import pandas as pd

from vmm.forecasters import Forecaster
from vmm.forecasters.econometric import FLOOR, HORIZON, fit_cutoff, har_design
from vmm.variance import month_ends, next_month_label

LGBM_PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=50, n_estimators=300, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, deterministic=True, force_row_wise=True, n_jobs=1,
                   verbose=-1)
CHRONOS2_REVISION = "18128c7b4f3fd286f06d6d4efe1d252f1d2a9a7c"  # pinned model revision
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
Z90 = 1.2815515655446004


def _logmean(s: pd.Series, w: int) -> pd.Series:
    return np.log(np.maximum(s.rolling(w, min_periods=w).mean(), FLOOR))


def lgbm_features(r: pd.Series, market_r: pd.Series, vix: pd.Series | None) -> pd.DataFrame:
    """Daily features from data up to each day: own and market variance levels, bear state, past return, VIX."""
    x = r.dropna()
    m = market_r.dropna()
    F = pd.DataFrame({
        "log_rv21": _logmean(x ** 2, 21), "log_rv63": _logmean(x ** 2, 63), "log_rv126": _logmean(x ** 2, 126),
        "ret21": x.rolling(21, min_periods=21).sum(),
    })
    F["log_mkt21"] = _logmean(m ** 2, 21).reindex(x.index)
    F["log_mkt126"] = _logmean(m ** 2, 126).reindex(x.index)
    F["bear"] = (np.log1p(m).rolling(504, min_periods=504).sum() < 0).astype(float).where(
        np.log1p(m).rolling(504, min_periods=504).sum().notna()).reindex(x.index)
    if vix is not None:
        F["log_vix"] = np.log(vix).reindex(x.index, method="ffill", limit=5)
    return F


def _rows(F: pd.DataFrame, y: pd.Series, cutoff: pd.Timestamp, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Training rows with all non-VIX features and a target window ending on or before the cutoff."""
    D = F.join(y, how="inner")
    need = [c for c in D.columns if c != "log_vix"]
    D = D.dropna(subset=need)
    pos = pd.Series(np.arange(len(index)), index=index).reindex(D.index) + HORIZON
    inside = pos < len(index)
    end = pd.Series(pd.NaT, index=D.index, dtype="datetime64[ns]")
    end[inside] = index[pos[inside].astype(int).to_numpy()]
    return D[inside & (end <= cutoff)]


def lgbm(market_r: pd.Series, vix: pd.Series | None, seeds: tuple[int, ...] = (0, 1, 2),
         min_train_days: int = 1000) -> Forecaster:
    """Gradient boosting on log next-21-day variance; annual refits; Duan smearing; seed-averaged."""
    import lightgbm as lgb

    def f(r: pd.Series) -> pd.Series:
        x = r.dropna()
        F = lgbm_features(x, market_r, vix)
        _, y = har_design(x, HORIZON)
        fits: dict = {}
        out = {}
        for me in month_ends(x.index):
            cut = fit_cutoff(me)
            if (x.index <= cut).sum() < min_train_days:
                continue
            if cut not in fits:
                D = _rows(F, y, cut, x.index)
                if len(D) < 250:
                    continue
                models = []
                for s in seeds:
                    mdl = lgb.LGBMRegressor(random_state=s, **LGBM_PARAMS).fit(D[F.columns], D["target"])
                    smear = float(np.mean(np.exp(D["target"].to_numpy() - mdl.predict(D[F.columns]))))
                    models.append((mdl, smear))
                fits[cut] = models
            row = F.loc[[me]]
            if row.drop(columns=["log_vix"], errors="ignore").isna().any(axis=None):
                continue
            out[next_month_label(me)] = float(np.mean([np.exp(m.predict(row)[0]) * s for m, s in fits[cut]]))
        return pd.Series(out, dtype=float).sort_index()
    f.__name__ = "lgbm"
    return f


def chronos_proxy(r: pd.Series) -> pd.Series:
    """Log of the 5-day mean squared return, the daily input series given to Chronos-2."""
    x = r.dropna()
    return np.log(np.maximum((x ** 2).rolling(5, min_periods=5).mean(), FLOOR))


def lognormal_sum(median: np.ndarray, q10: np.ndarray, q90: np.ndarray) -> float:
    """Sum over days of exp(m + s^2/2), with s from the 10%-90% decile spread of a normal."""
    s = (np.asarray(q90) - np.asarray(q10)) / (2 * Z90)
    return float(np.exp(np.asarray(median) + 0.5 * s ** 2).sum())


_PIPE = {}


def resolve_device(device: str = "auto") -> str:
    """"cuda" when a CUDA device is available and wanted, otherwise "cpu" (slower, same forecasts)."""
    import torch
    if device == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _pipeline(device: str):
    device = resolve_device(device)
    if device not in _PIPE:
        from chronos import Chronos2Pipeline
        _PIPE[device] = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device,
                                                         revision=CHRONOS2_REVISION)
    return _PIPE[device]


def chronos2(context_len: int = 512, device: str = "auto", min_context: int = 252, batch_size: int = 256) -> Forecaster:
    """Zero-shot Chronos-2 on the log 5-day variance proxy; 21-day deciles mapped by the lognormal mean."""
    def f(r: pd.Series) -> pd.Series:
        p = chronos_proxy(r).dropna()
        origins = [me for me in month_ends(p.index) if (p.index <= me).sum() >= min_context]
        if not origins:
            return pd.Series(dtype=float)
        ctx = [p.loc[:me].to_numpy()[-context_len:].astype(np.float32) for me in origins]
        q, _ = _pipeline(device).predict_quantiles(ctx, prediction_length=HORIZON, quantile_levels=QUANTILES,
                                                   batch_size=batch_size)
        Q = np.sort(np.stack([x.squeeze(0).float().cpu().numpy() for x in q]), axis=-1)
        vals = [lognormal_sum(Q[i, :, 4], Q[i, :, 0], Q[i, :, 8]) for i in range(len(origins))]
        return pd.Series(vals, index=[next_month_label(me) for me in origins], dtype=float)
    f.__name__ = "chronos2"
    return f
