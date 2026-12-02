import numpy as np
import pandas as pd

from vmm import replication as RP


def _data(years=14, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("1994-01-03", periods=252 * years)
    mkt = pd.Series(rng.normal(0.0004, 0.011, len(idx)), index=idx)
    vol = 0.01 * np.exp(np.convolve(rng.normal(0, 0.25, len(idx)), np.ones(25) / 25, mode="same"))
    r = pd.Series(rng.standard_normal(len(idx)) * vol + 0.0004, index=idx)
    return r, mkt


def test_replication_columns_and_periods():
    r, mkt = _data()
    periods = {"1994-2007": ("1994-01", "2007-12"), "2000-2007": ("2000-01", "2007-12")}
    tab = RP.replication_table(r, mkt, periods)
    assert list(tab.index.names) == ["strategy", "period"]
    assert set(tab.index.get_level_values("strategy")) == {"unmanaged", "bsc_uncapped", "mm_full", "dm_full"}
    for col in ("sharpe", "mean_ann", "vol_ann", "skew", "kurt", "worst_month", "mdd", "w_min", "w_max", "w_mean",
                "scale_turnover", "n", "first_month"):
        assert col in tab.columns
    u = tab.loc[("unmanaged", "2000-2007")]
    assert u["w_min"] == 1.0 and u["scale_turnover"] == 0.0


def test_bsc_uncapped_targets_twelve_percent():
    r, mkt = _data(years=20, seed=1)
    tab = RP.replication_table(r, mkt, {"all": ("1996-01", "2013-12")})
    assert 0.09 < tab.loc[("bsc_uncapped", "all"), "vol_ann"] < 0.15
