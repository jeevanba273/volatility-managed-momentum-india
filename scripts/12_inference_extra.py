"""Further inference from the saved returns, for every tier: each strategy's own Sharpe ratio with a bootstrap
interval and a test against zero; the certainty-equivalent gain at optimal leverage with an interval; a basic (not
studentised) bootstrap test of the Sharpe-ratio difference; every strategy, including the Cederburg et al.
combination, against the unmanaged series on the same months; and returns sorted by the headline variance forecast.

Also: left-tail differences with intervals, one-sided tests, the size of the tests under an imposed null with the
observed p-values calibrated against it (against the unmanaged series and against the constant exposure), the mean
return (of the long-short series and of each leg) in the most volatile third of months, and the return of the
managed book over the constant exposure split between the two legs.

Outputs: results/eval/inference_extra.json, terciles.parquet, mechanism.json, size_study.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vmm import pipeline as PL
from vmm.config import load_config
from vmm.data.iima import to_monthly
from vmm.data.inputs import load_study_data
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
                "p_one_sided": T.sharpe_diff_boot(x, u, reps=reps, alternative="greater"),
                "tails": T.tail_difference(x, u, reps=reps),
                "alpha_vs_unmanaged": span["alpha_ann"], "t_alpha_vs_unmanaged": span["t"]}
    return out


def leg_returns(tier: str, data: dict | None) -> pd.DataFrame | None:
    """Monthly winner and loser leg returns (excess of cash) behind a tier's unmanaged long-short return."""
    if tier == "tier1" and data is not None:
        lg = PL.leg_returns_monthly(data)
        rf = to_monthly(data["factors"].RF).reindex(lg.index)
        return pd.DataFrame({"winners": 0.5 * (lg["WS"] + lg["WB"]) - rf, "losers": 0.5 * (lg["LS"] + lg["LB"]) - rf})
    if tier == "F":
        st = ROOT / "data" / "derived" / "stock_tiers"
        w = pd.read_parquet(st / "weights_F.parquet")
        r = pd.read_parquet(st / "stock_returns_F.parquet").reindex(index=w.index, columns=w.columns)
        return pd.DataFrame({"winners": (w.clip(lower=0) * r).sum(axis=1, min_count=1),
                             "losers": (-w.clip(upper=0) * r).sum(axis=1, min_count=1)})  # futures: already excess
    return None


def mechanism(tier: str, win: pd.DataFrame, fc: pd.Series, data: dict | None) -> dict:
    """Mean return in the third of months with the highest variance forecast minus the rest (Newey-West), for the
    unmanaged long-short return and, where available, for each leg; also without 2009."""
    series = {"long_short": win["unmanaged|gross"]}
    legs = leg_returns(tier, data)
    if legs is not None:
        series |= {k: legs[k].reindex(win.index) for k in legs}
    out = {}
    for k, s in series.items():
        out[k] = PF.high_third_regression(s, fc.reindex(win.index))
        keep = s.index.year != 2009
        out[f"{k}_without_2009"] = PF.high_third_regression(s[keep], fc.reindex(win.index)[keep])
    return out


def main(reps: int = 10000) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    gamma = cfg["strategy"]["gamma"]
    out, terc, mech, size = {}, [], {}, {}
    data = load_study_data(cfg, ROOT)
    for tier in TIERS:
        path = RES / f"returns_{tier}.parquet"
        if not path.exists():
            continue
        s0, s1 = tier_window(cfg, tier)
        win = PL.common_months(pd.read_parquet(path).loc[s0:s1])
        out[tier] = {s: strategy_stats(win, s, gamma, reps) for s in STRATEGIES if f"{s}|net" in win}
        # Left tail of BSC against the constant exposure with the same average risk: timing, not lower exposure.
        x, s = win["bsc_rv126|net"], win["static_matched|net"]
        out[tier]["bsc_vs_constant_tails"] = T.tail_difference(x, s, reps=reps)
        out[tier]["bsc_vs_constant"] = {"p_two_sided": T.sharpe_diff_boot(x, s, reps=reps),
                                        "p_one_sided": T.sharpe_diff_boot(x, s, reps=reps, alternative="greater")}
        fc = pd.read_parquet(RES / f"forecasts_{tier}.parquet")["rv126"]
        tab = PF.forecast_terciles(win["unmanaged|gross"], fc.reindex(win.index))
        terc.append(tab.assign(tier=tier).rename_axis("tercile").reset_index())
        mech[tier] = mechanism(tier, win, fc, data)
        legs = leg_returns(tier, data)
        if legs is not None:
            mech[tier]["timing_by_leg"] = PF.timing_gain_by_leg(win["bsc_rv126|w"], win["static_matched|w"],
                                                                 legs["winners"].reindex(win.index),
                                                                 legs["losers"].reindex(win.index))
        if tier in ("tier1", "F"):
            u, b = out[tier]["bsc_rv126"], out[tier]["bsc_vs_constant"]
            size[tier] = T.size_study(x, win["unmanaged|net"], outer=5000, inner=999,
                                      observed={"studentised": u["p_vs_unmanaged"], "one_sided": u["p_one_sided"]})
            size[tier]["vs_constant"] = T.size_study(x, s, outer=5000, inner=999, seed=1,
                                                     observed={"studentised": b["p_two_sided"],
                                                               "one_sided": b["p_one_sided"]})
            print(tier, "calibrated", json.dumps(size[tier]["calibrated"]),
                  json.dumps(size[tier]["vs_constant"]["calibrated"]))
        print(tier, json.dumps({s: {k: round(v, 3) for k, v in d.items() if isinstance(v, float)}
                                for s, d in out[tier].items()}))
    (RES / "eval" / "inference_extra.json").write_text(json.dumps(out, indent=2) + "\n")
    (RES / "eval" / "mechanism.json").write_text(json.dumps(mech, indent=2) + "\n")
    (RES / "eval" / "size_study.json").write_text(json.dumps(size, indent=2) + "\n")
    pd.concat(terc).to_parquet(RES / "eval" / "terciles.parquet")


if __name__ == "__main__":
    import sys
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    main(int(nums[0]) if nums else 10000)
