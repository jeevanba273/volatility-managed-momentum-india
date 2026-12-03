"""Crash anatomy (tier 1) and the India VIX extension.

Outputs: results/crash/{crash_months,episodes_loss,episodes_recovery,option_regressions}.parquet,
results/crash/{crash_months_futures,option_regressions_futures}.parquet (tier F),
results/vix/{accuracy,perf,tests}.parquet.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from vmm import costs as C
from vmm import crash
from vmm import futures_tier as FT
from vmm import pipeline as PL
from vmm import recipes as R
from vmm import vix as VX
from vmm.config import load_config
from vmm.data.inputs import load_stock_tiers, load_study_data
from vmm.data.iima import to_monthly
from vmm.evaluate import forecast as FE
from vmm.evaluate import perf as PF
from vmm.evaluate import tests as T
from vmm.forecasters import econometric, simple
from vmm.variance import realised_variance_monthly

ROOT = Path(__file__).resolve().parents[1]

STRATS = ["unmanaged", "bsc_rv126", "bsc_ewma1", "bsc_har", "wang_yan", "semivol", "dm_rt", "mm_rt", "cowy"]


def crash_futures_part(cfg: dict, data: dict, out: Path) -> None:
    """Tier F: worst months (worst 4% of its evaluation months) with the legs, the BSC exposure and managed returns,
    and the option-like regression of tier F and its legs over all months."""
    st = load_stock_tiers(ROOT / "data" / "derived" / "stock_tiers")
    if st is None:
        print("tier F crash anatomy skipped: stock tiers not built")
        return
    f = data["factors"]
    legs = FT.leg_returns(st["holdings"]["F"]["weights"], st["holdings"]["F"]["returns"])
    F_m = st["monthly"]["F"]
    ret = pd.read_parquet(ROOT / "results" / "returns_F.parquet")
    s0, s1 = cfg["sample"]["eval_start_stock"], cfg["sample"]["eval_end"]
    cm = crash.crash_months(F_m.loc[s0:s1], q=0.04)
    net = pd.DataFrame({s: ret[f"{s}|net"] for s in ("unmanaged", "bsc_rv126", "cowy")})
    tab = pd.concat([F_m.rename("F").reindex(cm), legs.reindex(cm), ret["bsc_rv126|w"].rename("w_bsc").reindex(cm),
                     net.reindex(cm)], axis=1)
    tab.to_parquet(out / "crash_months_futures.parquet")
    mkt_m = to_monthly(f.MF)
    bear = R.bear_indicator(to_monthly(f.MF + f.RF), 24)
    regs = {name: crash.option_regression(y, mkt_m, bear) for name, y in
            {"F": F_m, "winners": legs.winners, "losers": legs.losers}.items()}
    pd.DataFrame(regs).T.to_parquet(out / "option_regressions_futures.parquet")
    print("tier F crash months:", [d.strftime("%Y-%m") for d in cm])
    print(tab.round(3).to_string())
    print(pd.DataFrame(regs).T[["b0", "b_B", "b_BU", "t_b_BU", "n"]].round(3).to_string())


def crash_part(cfg: dict, data: dict, out: Path) -> None:
    f, legs = data["factors"], data["legs"]
    wml_m = to_monthly(f.WML)
    legs_m = PL.monthly_base(legs.reindex(f.index).WB).to_frame("WB")
    for c in ("WS", "LB", "LS"):
        legs_m[c] = PL.monthly_base(legs.reindex(f.index)[c])
    dec = crash.leg_decomposition(legs_m)
    ret = pd.read_parquet(ROOT / "results" / "returns_tier1.parquet")
    net = pd.DataFrame({s: ret[f"{s}|net"] for s in STRATS})
    cm = crash.crash_months(wml_m, q=0.02)
    tab = pd.concat([wml_m.rename("wml").reindex(cm), dec.reindex(cm), net.reindex(cm)], axis=1)
    tab.to_parquet(out / "crash_months.parquet")
    ep = crash.drawdown_episodes(wml_m, threshold=-0.20)
    ep.to_parquet(out / "episodes.parquet")
    gross = pd.DataFrame({s: ret[f"{s}|gross"] for s in STRATS})
    crash.episode_table(gross, ep, "loss").assign(start=ep.start, trough=ep.trough).to_parquet(out / "episodes_loss.parquet")
    crash.episode_table(gross, ep, "recovery").assign(trough=ep.trough, end=ep.end).to_parquet(out / "episodes_recovery.parquet")
    mkt_m = to_monthly(f.MF)
    bear = R.bear_indicator(to_monthly(f.MF + f.RF), 24)
    regs = {name: crash.option_regression(y, mkt_m, bear) for name, y in
            {"wml": wml_m, "tier1": dec.winners + dec.losers, "winners": dec.winners, "losers": dec.losers}.items()}
    pd.DataFrame(regs).T.to_parquet(out / "option_regressions.parquet")
    print("crash months:", [d.strftime("%Y-%m") for d in cm])
    print(ep.to_string())
    print(pd.DataFrame(regs).T[["b0", "b_B", "b_BU", "t_b_BU", "n"]].round(3).to_string())


def vix_part(cfg: dict, data: dict, out: Path) -> None:
    f, vix = data["factors"], data["vix"]
    r = f.WML
    base_m = PL.monthly_base(r)
    fc = pd.DataFrame({"vix": VX.vix_forecaster(vix)(r), "rv126": simple.rolling_rv(126)(r),
                       "har": econometric.har()(r)})
    s0, s1 = "2010-01", cfg["sample"]["eval_end"]
    rv = realised_variance_monthly(r)
    FE.accuracy_table(rv.loc[s0:s1], fc.loc[s0:s1].dropna(), bench="rv126", reps=10000).to_parquet(out / "accuracy.parquet")
    tgt, cap = cfg["strategy"]["target_ann"], cfg["strategy"]["cap"]
    w_rv = R.bsc_weights(fc["rv126"], tgt, cap)
    W = pd.DataFrame({"unmanaged": 1.0, "bsc_rv126": w_rv, "bsc_vix": R.bsc_weights(fc["vix"], tgt, cap),
                      "vix_conditional": VX.conditional_weights(vix, w_rv, 0.8)}, index=base_m.index)
    sched_path = ROOT / "configs" / "cost_schedule.csv"
    schedule = C.cost_schedule(sched_path) if sched_path.exists() else None
    ret = PL.tier_returns("tier1", base_m, W, cfg, schedule)
    win = ret.loc[s0:s1]
    rows, tests = [], []
    for s in W.columns:
        x = win[f"{s}|net"].dropna()
        p = PF.perf_table(x)
        p["strategy"] = s
        rows.append(p)
        if s != "unmanaged":
            u = win["unmanaged|net"].reindex(x.index)
            tests.append({"strategy": s, "sr_diff_boot_p": T.sharpe_diff_boot(x, u), "jk_p": T.jk_memmel(x, u)[1],
                          **{f"span_{k}": v for k, v in T.spanning_alpha(x, u).items()}})
    pd.DataFrame(rows).set_index("strategy").to_parquet(out / "perf.parquet")
    pd.DataFrame(tests).set_index("strategy").to_parquet(out / "tests.parquet")
    print(pd.DataFrame(rows).set_index("strategy")[["sharpe", "ce_ann", "mdd", "worst_month", "n"]].round(3).to_string())


if __name__ == "__main__":
    cfg = load_config(ROOT / "configs" / "default.yaml")
    data = load_study_data(cfg, ROOT)
    (ROOT / "results" / "crash").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "vix").mkdir(parents=True, exist_ok=True)
    crash_part(cfg, data, ROOT / "results" / "crash")
    crash_futures_part(cfg, data, ROOT / "results" / "crash")
    vix_part(cfg, data, ROOT / "results" / "vix")
