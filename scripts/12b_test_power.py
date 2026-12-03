"""How reliable are the Sharpe-ratio tests in these data? For tiers 1 and F: the one-sided test with other block
lengths, against the unmanaged series and against the constant exposure; the power of the one-sided and two-sided
tests when the managed series' Sharpe ratio is higher by a given gap, and the smallest gap the one-sided test
detects with 80% power; and the size of both tests in samples simulated from a GJR-GARCH(1,1)-t model of the
unmanaged daily returns, which do not reuse the observed months.

Output: results/eval/test_power.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from vmm import pipeline as PL
from vmm.config import load_config
from vmm.data.inputs import load_stock_tiers, load_study_data
from vmm.evaluate import simulate as SIM
from vmm.evaluate import tests as T

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GAPS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def main(reps: int = 10000) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    data = load_study_data(cfg, ROOT)
    daily = {"tier1": PL.iima_inputs(data, cfg)["daily"]["tier1"],
             "F": load_stock_tiers(ROOT / "data" / "derived" / "stock_tiers")["daily"]["F"]}
    out = {}
    for tier in ("tier1", "F"):
        s0 = cfg["sample"]["eval_start_stock"] if tier in PL.STOCK_TIERS else cfg["sample"]["eval_start"]
        win = PL.common_months(pd.read_parquet(RES / f"returns_{tier}.parquet").loc[s0:cfg["sample"]["eval_end"]])
        x, u, c = win["bsc_rv126|net"], win["unmanaged|net"], win["static_matched|net"]
        d = daily[tier].dropna()
        out[tier] = {
            "one_sided_by_block": {
                "vs_unmanaged": {b: T.sharpe_diff_boot(x, u, block=b, reps=reps, alternative="greater")
                                 for b in (3, 6, 12, 24)},
                "vs_constant": {b: T.sharpe_diff_boot(x, c, block=b, reps=reps, alternative="greater")
                                for b in (3, 6, 12, 24)}},
            "power": T.power_study(x, u, deltas=GAPS, outer=1000, inner=999),
            "garch_size": SIM.garch_null_size(d.loc[:win.index[-1]], n_months=len(win), sims=1000, inner=999),
        }
        print(tier, json.dumps({k: v for k, v in out[tier].items() if k != "garch_size"}, default=str),
              json.dumps({k: out[tier]["garch_size"][k] for k in ("two_sided", "one_sided")}), flush=True)
    (RES / "eval" / "test_power.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
