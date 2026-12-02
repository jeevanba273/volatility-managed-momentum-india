"""Original-form replication of the published recipes on the IIMA momentum factor. Output: results/eval/replication.parquet."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from vmm.config import load_config
from vmm.data.inputs import load_study_data
from vmm.replication import replication_table

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    cfg = load_config(ROOT / "configs" / "default.yaml")
    data = load_study_data(cfg, ROOT)
    f = data["factors"]
    periods = {"1994-2025": ("1994-01", "2025-12"), "2004-2025": (cfg["sample"]["eval_start"], cfg["sample"]["eval_end"])}
    tab = replication_table(f.WML, f.MF + f.RF, periods)
    out = ROOT / "results" / "eval" / "replication.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(out)
    pd.set_option("display.width", 200)
    print(tab[["sharpe", "mean_ann", "vol_ann", "skew", "kurt", "worst_month", "mdd", "w_min", "w_max", "w_mean",
               "scale_turnover", "n", "first_month"]].round(3).to_string())
