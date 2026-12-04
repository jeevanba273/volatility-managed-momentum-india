"""Build the LaTeX tables (paper/tables/*.tex) and PDF figures (paper/figures/*.pdf) from results/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from vmm import figures as FG
from vmm import paper_tables as PT
from vmm.config import load_config
from vmm.data.inputs import load_study_data
from vmm.variance import realised_variance_monthly

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def _json(p: Path):
    return json.loads(p.read_text())


def load_results(cfg: dict) -> dict:
    ev, cr, vx, rb = RES / "eval", RES / "crash", RES / "vix", RES / "robust"
    tiers = PT.TIERS
    res = {
        "eval_window": (cfg["sample"]["eval_start"], cfg["sample"]["eval_end"]),
        "eval_window_stock": (cfg["sample"]["eval_start_stock"], cfg["sample"]["eval_end"]),
        "nse_check": _json(RES / "nse" / "adjustment_check.json"),
        "stock_check": _json(RES / "nse" / "stock_tiers_check.json"),
        "perf": {t: pd.read_parquet(ev / f"perf_{t}.parquet") for t in tiers},
        "tests": {t: pd.read_parquet(ev / f"tests_{t}.parquet") for t in tiers},
        "breakeven": {t: pd.read_parquet(ev / f"breakeven_{t}.parquet")["breakeven_one_way"] for t in tiers},
        "breakeven_zero": {t: pd.read_parquet(ev / f"breakeven_zero_{t}.parquet")["breakeven_zero_sharpe"]
                           for t in tiers},
        "returns": {t: pd.read_parquet(RES / f"returns_{t}.parquet") for t in tiers},
        "snooping": {t: _json(ev / f"snooping_{t}.json") for t in tiers},
        "accuracy": pd.read_parquet(ev / "accuracy_tier1.parquet"),
        "link": _json(ev / "link_tier1.json"),
        "replication": pd.read_parquet(ev / "replication.parquet"),
        "crash_months": pd.read_parquet(cr / "crash_months.parquet"),
        "episodes": pd.read_parquet(cr / "episodes.parquet"),
        "episodes_loss": pd.read_parquet(cr / "episodes_loss.parquet"),
        "episodes_recovery": pd.read_parquet(cr / "episodes_recovery.parquet"),
        "option_regressions": pd.read_parquet(cr / "option_regressions.parquet"),
        "crash_months_futures": pd.read_parquet(cr / "crash_months_futures.parquet"),
        "option_regressions_futures": pd.read_parquet(cr / "option_regressions_futures.parquet"),
        "vix_perf": pd.read_parquet(vx / "perf.parquet"),
        "vix_tests": pd.read_parquet(vx / "tests.parquet"),
        "vix_accuracy": pd.read_parquet(vx / "accuracy.parquet"),
        "forecasts": pd.read_parquet(RES / "forecasts_tier1.parquet"),
        "inference_extra": _json(ev / "inference_extra.json"),
        "terciles": pd.read_parquet(ev / "terciles.parquet"),
        "mechanism": _json(ev / "mechanism.json"),
        "size_study": _json(ev / "size_study.json"),
        "test_power": _json(ev / "test_power.json") if (ev / "test_power.json").exists() else {},
        "crash_audit": pd.read_csv(RES / "nse" / "crash_audit.csv"),
        "crash_audit_summary": _json(RES / "nse" / "external_check.json").get("crash_audit", {}),
        "minimum_capital": _json(rb / "stock_minimum_capital.json"),
        "robust": {k: pd.read_parquet(rb / f"{k}.parquet") for k in
                   ("target_cap", "rebalance_refit", "costs_turnover", "subperiods", "drift_headline",
                    "no_survivorship", "index_managed", "singh", "stock_dm_late", "stock_cost_stress",
                    "stock_value_weighted", "stock_margin", "first_run",
                    "stock_construction", "stock_cap1", "stock_raw_zero_return", "stock_ban_roll",
                    "stock_cash_dividends") if (rb / f"{k}.parquet").exists()}
                  | {"drift": _json(rb / "drift.json"), "momentum_index": _json(rb / "momentum_index.json"),
                     "singh_states": _json(rb / "singh_states.json")},
    }
    nse = RES / "nse"  # spreads measured from licensed one-minute bars (stages 09b, 09c, 11f), when present
    if (nse / "futures_intraday_spreads.json").exists():
        res["measured_spreads"] = {"futures": _json(nse / "futures_intraday_spreads.json")}
        for key, name in (("cash", "intraday_spreads.json"), ("quotes", "quote_check.json")):
            if (nse / name).exists():
                res["measured_spreads"][key] = _json(nse / name)
    acc = res["accuracy"]
    if "model" in acc.columns:
        res["accuracy"] = acc.set_index("model")
    data = load_study_data(cfg, ROOT)
    res["realised_variance"] = realised_variance_monthly(data["factors"].WML)
    return res


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    res = load_results(cfg)
    tdir = ROOT / "paper" / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    for name, tex in PT.build_all(res).items():
        (tdir / f"{name}.tex").write_text(tex, encoding="utf-8")
        print("table", name)
    for p in FG.build_all(res, ROOT / "paper" / "figures"):
        print("figure", p.name)
    counts = pd.read_parquet(ROOT / "data" / "derived" / "stock_tiers" / "counts.parquet")
    facts = PT.paper_facts(res["returns"]["F"], res["returns"]["FL"], counts, res["eval_window_stock"])
    facts["traded"] = {t: PT.trading_facts(res["returns"][t], res["eval_window_stock"] if t in PT.STOCK_TIERS
                                           else res["eval_window"]) for t in PT.TIERS}
    facts["exposure_tier1"] = PT.exposure_extremes(res["returns"]["tier1"], res["forecasts"]["rv126"],
                                                   res["eval_window"])
    (RES / "eval" / "facts.json").write_text(json.dumps(facts, indent=2) + "\n")
    print("facts", json.dumps(facts))


if __name__ == "__main__":
    main()
