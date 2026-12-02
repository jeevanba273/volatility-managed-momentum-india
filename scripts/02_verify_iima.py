"""Verification gate for the pinned IIMA release.

Checks coverage and missing values, rebuilds WML from its four legs, confirms that MF is the market premium by
reproducing the release page's 'since 01-Jan-1994' annualised geometric means, and measures drift against the
earlier release. Stops with a non-zero exit code if a mandatory check fails.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from vmm.config import load_config
from vmm.data import iima

ROOT = Path(__file__).resolve().parents[1]

# Release 2025-12 page, table "Factor Returns", column "Since 01-Jan-1994" (annualised geometric mean, per cent).
PAGE_SINCE_1994 = {"MF": 4.93, "SMB": -3.71, "HML": 6.61, "WML": 10.65}


def geo_ann(monthly: pd.Series) -> float:
    m = monthly.dropna()
    return float((np.prod(1 + m.to_numpy()) ** (12 / len(m)) - 1) * 100)


def files(release: str, raw: Path, sba: bool = True) -> tuple[Path, Path, Path]:
    suf = "_SurvivorshipBiasAdjusted" if sba else ""
    d = raw / "iima" / release
    return (d / f"{release}_FourFactors_and_Market_Returns_Daily{suf}.csv",
            d / f"{release}_Size_Momentum_Portfolio_Returns_Daily{suf}.csv",
            d / f"{release}_FourFactors_and_Market_Returns_Monthly{suf}.csv")


def main() -> int:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    raw = ROOT / cfg["data"]["raw_dir"]
    rel, drift_rel = cfg["data"]["release"], cfg["data"]["drift_release"]
    fd, ld, fm = files(rel, raw)
    factors, legs = iima.load_factors(fd), iima.load_legs(ld)
    report = iima.verify_release(factors, legs)

    monthly = iima.load_factors(fm)
    since = monthly.loc["1994-01-01":]
    reproduced = {k: round(geo_ann(since[k]), 2) for k in PAGE_SINCE_1994}
    report["page_since_1994"] = PAGE_SINCE_1994
    report["reproduced_since_1994"] = reproduced
    mf_match = abs(reproduced["MF"] - PAGE_SINCE_1994["MF"]) <= 0.10
    report["mf_is_excess"] = bool(mf_match)
    report["notes"].append(
        "MF confirmed as the market premium (excess return): the release page labels it 'Market premium' and its "
        f"since-1994 annualised geometric mean {PAGE_SINCE_1994['MF']}% is reproduced as {reproduced['MF']}% "
        "from the monthly file." if mf_match else
        f"MF not reproduced: page {PAGE_SINCE_1994['MF']}% vs file {reproduced['MF']}%; treat MF definition as open.")

    fd2, ld2, _ = files(drift_rel, raw)
    w_old = iima.load_factors(fd2).WML
    common = factors.index.intersection(w_old.index)
    report["drift"] = {
        "release": drift_rel,
        "common_days": int(len(common)),
        "wml_corr": float(np.corrcoef(factors.WML.loc[common], w_old.loc[common])[0, 1]),
        "wml_mean_ann_diff_pct": float((factors.WML.loc[common].mean() - w_old.loc[common].mean()) * 252 * 100),
    }

    gate_fail = []
    if report["n_days"] < 7500:
        gate_fail.append("too few daily observations")
    if report["wml_rebuild_corr"] < 0.95:
        gate_fail.append("WML does not match its legs")
    if factors.RF.isna().any() or len(factors.RF) == 0:
        gate_fail.append("risk-free rate missing")
    report["gate_passed"] = not gate_fail
    report["gate_failures"] = gate_fail

    out = ROOT / "results" / "verify_iima.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not gate_fail else 1


if __name__ == "__main__":
    sys.exit(main())
