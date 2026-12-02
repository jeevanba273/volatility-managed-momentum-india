"""Run the full study on the pinned data: forecasts, weights, returns and evaluation for every tier.

Tiers: the four IIMA tiers and, once scripts/06_build_nse_panel.py has built them, the stock-level tiers F, FL
and FH (evaluated from sample.eval_start_stock).
Outputs (results/): forecasts_<tier>.parquet, weights_<tier>.parquet, returns_<tier>.parquet and, in results/eval/,
perf_<tier>.parquet, tests_<tier>.parquet, breakeven_<tier>.parquet, accuracy_<tier>.parquet,
snooping_<tier>.json (with the rules left out because their real-time weights start too late), link_<tier>.json
and headline.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from vmm import costs as C
from vmm import pipeline as PL
from vmm.config import load_config
from vmm.data import inputs

ROOT = Path(__file__).resolve().parents[1]
STOCK_TIERS_DIR = ROOT / "data" / "derived" / "stock_tiers"


def save_tier(tier: str, r: dict, res_dir: Path) -> None:
    """Write one tier's results; called as each tier finishes, so a later failure loses nothing."""
    ev = res_dir / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    r["forecasts"].to_parquet(res_dir / f"forecasts_{tier}.parquet")
    r["weights"].to_parquet(res_dir / f"weights_{tier}.parquet")
    r["returns"].to_parquet(res_dir / f"returns_{tier}.parquet")
    r["perf"].to_parquet(ev / f"perf_{tier}.parquet")
    r["tests"].to_parquet(ev / f"tests_{tier}.parquet")
    r["breakeven"].to_frame().to_parquet(ev / f"breakeven_{tier}.parquet")
    r["accuracy"].to_parquet(ev / f"accuracy_{tier}.parquet")
    r["breakeven_zero"].to_frame().to_parquet(ev / f"breakeven_zero_{tier}.parquet")
    snoop = {**r["snooping"], "late_rules": r["late_rules"], "leave_2008_09_out": r["leave_out"]}
    (ev / f"snooping_{tier}.json").write_text(json.dumps(snoop, indent=2, default=str) + "\n")
    (ev / f"link_{tier}.json").write_text(json.dumps(r["link"], indent=2) + "\n")
    print(f"{tier}: saved ({time.strftime('%H:%M')})", flush=True)


def main(reps: int = 10000) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    sched_path = ROOT / "configs" / "cost_schedule.csv"
    schedule = C.cost_schedule(sched_path) if sched_path.exists() else None
    print("statutory cost schedule:", "yes" if schedule is not None else "not present (scenario costs only)")
    t0 = time.time()
    data = inputs.load_study_data(cfg, ROOT)
    st = inputs.load_stock_tiers(STOCK_TIERS_DIR)
    if st is None:
        print("stock-level tiers not built (run scripts/06_build_nse_panel.py); IIMA tiers only")
    else:
        data["stock_tiers"] = st
    res_dir = ROOT / "results"
    out = PL.run_all(data, cfg, schedule, reps=reps, stock_tiers=PL.STOCK_TIERS if st is not None else (),
                     on_tier=lambda tier, r: save_tier(tier, r, res_dir))
    (res_dir / "eval" / "headline.json").write_text(json.dumps(out["headline"], indent=2) + "\n")
    print(json.dumps(out["headline"], indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10000)
