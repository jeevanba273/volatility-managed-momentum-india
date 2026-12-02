"""Further inference from the saved returns, for every tier: each strategy's own Sharpe ratio with a bootstrap
interval and a test against zero; the certainty-equivalent gain at optimal leverage with an interval; a basic (not
studentised) bootstrap test of the Sharpe-ratio difference; every strategy, including the Cederburg et al.
combination, against the unmanaged series on the same months; and returns sorted by the headline variance forecast.

Outputs: results/eval/inference_extra.json, results/eval/terciles.parquet.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vmm import pipeline as PL
from vmm.config import load_config
from vmm.evaluate import perf as PF
from vmm.evaluate import tests as T

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TIERS = (*PL.TIERS, *PL.STOCK_TIERS)
STRATEGIES = ("unmanaged", "static_matched", "bsc_rv126", "dm_rt", "cowy")


def tier_window(cfg: dict, tier: str) -> tuple[str, str]:
    start = cfg["sample"]["eval_start_stock"] if tier in PL.STOCK_TIERS else cfg["sample"]["eval_start"]
    return start, cfg["sample"]["eval_end"]


def strategy_stats(win: pd.DataFrame, s: str, gamma: float, reps: int) -> dict:
    x = win[f"{s}|net"]
    lo, hi = T.sharpe_ci(x, reps=reps)
    out = {"sharpe": float(np.sqrt(12) * x.mean() / x.std()), "sharpe_lo": lo, "sharpe_hi": hi,
           "p_zero": T.sharpe_zero_p(x, reps=reps)}
    if s != "unmanaged":
        u = win["unmanaged|net"]
        clo, chi = PF.ce_gain_optimal_ci(x, u, gamma, reps=reps)
        span = T.spanning_alpha(x, u)
        out |= {"ce_opt": PF.ce_gain_optimal(x, u, gamma), "ce_opt_lo": clo, "ce_opt_hi": chi,
                "p_basic": T.sharpe_diff_basic_p(x, u, reps=reps), "p_vs_unmanaged": T.sharpe_diff_boot(x, u, reps=reps),
                "alpha_vs_unmanaged": span["alpha_ann"], "t_alpha_vs_unmanaged": span["t"]}
    return out


def main(reps: int = 10000) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    gamma = cfg["strategy"]["gamma"]
    out, terc = {}, []
    for tier in TIERS:
        path = RES / f"returns_{tier}.parquet"
        if not path.exists():
            continue
        s0, s1 = tier_window(cfg, tier)
        win = PL.common_months(pd.read_parquet(path).loc[s0:s1])
        out[tier] = {s: strategy_stats(win, s, gamma, reps) for s in STRATEGIES if f"{s}|net" in win}
        fc = pd.read_parquet(RES / f"forecasts_{tier}.parquet")["rv126"]
        tab = PF.forecast_terciles(win["unmanaged|gross"], fc.reindex(win.index))
        terc.append(tab.assign(tier=tier).rename_axis("tercile").reset_index())
        print(tier, json.dumps({s: {k: round(v, 3) for k, v in d.items()} for s, d in out[tier].items()}))
    (RES / "eval" / "inference_extra.json").write_text(json.dumps(out, indent=2) + "\n")
    pd.concat(terc).to_parquet(RES / "eval" / "terciles.parquet")


if __name__ == "__main__":
    import sys
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    main(int(nums[0]) if nums else 10000)
