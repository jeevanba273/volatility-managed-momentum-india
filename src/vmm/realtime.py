"""Look-ahead check: a month-t forecast must not change when data after month t-1 are removed."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from vmm.variance import month_ends, next_month_label


def assert_realtime(fn: Callable[[pd.Series], pd.Series], r: pd.Series, n_checks: int = 12, seed: int = 0,
                    rtol: float = 1e-12) -> None:
    """For random month-ends t: fn(r up to t) must give the same month-(t+1) value as fn(r)."""
    full = fn(r)
    mes = month_ends(r.dropna().index)[:-1]
    cands = [me for me in mes if next_month_label(me) in full.index and np.isfinite(full[next_month_label(me)])]
    cands = cands[len(cands) // 4:]  # skip the warm-up months
    assert cands, "no forecasts to check"
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(cands), size=min(n_checks, len(cands)), replace=False)
    for i in sorted(picks):
        me = cands[i]
        lab = next_month_label(me)
        trunc = fn(r.loc[:me])
        assert lab in trunc.index and np.isfinite(trunc[lab]), f"no forecast for {lab.date()} from data to {me.date()}"
        a, b = float(trunc[lab]), float(full[lab])
        assert np.isclose(a, b, rtol=rtol, atol=0.0), f"look-ahead at {lab.date()}: {a} vs {b}"
