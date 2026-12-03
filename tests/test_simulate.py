import numpy as np
import pandas as pd
import pytest

from vmm.evaluate import simulate as SIM
from vmm.evaluate import tests as T


def test_bsc_pair_scales_each_month_by_the_trailing_126_day_volatility():
    daily = np.tile([0.01, -0.01], (126 + 21 * 3) // 2 + 1)[: 126 + 21 * 3]
    u, m = SIM.bsc_pair(daily, days=21, window=126, target=0.12, cap=2.0)
    assert len(u) == len(m) == 3
    vol = np.sqrt(252 * np.mean(daily[:126] ** 2))  # annualised volatility from the last 126 squared returns
    first = np.prod(1 + daily[126:147]) - 1
    assert u[0] == pytest.approx(first)
    assert m[0] == pytest.approx(min(0.12 / vol, 2.0) * first)


def test_equal_sharpe_shift_makes_the_managed_sharpe_equal_the_unmanaged_one():
    rng = np.random.default_rng(1)
    u, m = rng.normal(0.01, 0.05, 500), rng.normal(0.02, 0.03, 500)
    d = SIM.equal_sharpe_shift(u, m)
    assert (m + d).mean() / (m + d).std() == pytest.approx(u.mean() / u.std())


def test_garch_null_size_reports_rejection_rates_from_simulated_paths():
    rng = np.random.default_rng(2)
    daily = pd.Series(rng.standard_t(5, 3000) * 0.01)
    out = SIM.garch_null_size(daily, n_months=60, sims=12, inner=99, long_months=600, seed=3)
    for k in ("two_sided", "one_sided"):
        assert 0.0 <= out[k]["reject_05"] <= 1.0 and 0.0 <= out[k]["reject_10"] <= 1.0
    assert out["two_sided"]["reject_05_up"] + out["two_sided"]["reject_05_down"] == pytest.approx(
        out["two_sided"]["reject_05"])
    assert np.isfinite(out["shift_monthly"]) and out["sims"] == 12 and "params" in out
