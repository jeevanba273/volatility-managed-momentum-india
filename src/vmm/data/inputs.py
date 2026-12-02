"""Study inputs: the pinned IIMA release and market files, and the stock-level tiers built from NSE files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from vmm.data import iima, market

STOCK_TIER_KEYS = ("F", "FL")  # FH holds the same stocks as FL


def load_study_data(cfg: dict, root: Path) -> dict:
    """IIMA factors and size-momentum portfolios, India VIX and the Nifty total-return indices."""
    rel = cfg["data"]["release"]
    d = root / cfg["data"]["raw_dir"] / "iima" / rel
    suf = "_SurvivorshipBiasAdjusted" if cfg["data"].get("survivorship_adjusted", True) else ""
    mk = root / cfg["data"]["raw_dir"] / "market"

    def req(name, fn):  # market files are required: a missing one would silently change the hedge and the VIX rows
        if not (mk / name).exists():
            raise FileNotFoundError(f"{mk / name} is missing; run scripts/03_fetch_market.py first")
        return fn(mk / name)
    return {
        "factors": iima.load_factors(d / f"{rel}_FourFactors_and_Market_Returns_Daily{suf}.csv"),
        "legs": iima.load_legs(d / f"{rel}_Size_Momentum_Portfolio_Returns_Daily{suf}.csv"),
        "vix": req("india_vix.csv", market.load_india_vix),
        "nifty50_tri": req("nifty50_tri.csv", market.load_index_tri),
        "momentum30_tri": req("nifty200_momentum30_tri.csv", market.load_index_tri),
    }


def save_stock_tiers(t: dict, out_dir: Path) -> None:
    """Write the output of vmm.futures_tier.build as parquet files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t["daily"].to_parquet(out_dir / "daily.parquet")
    t["monthly"].to_parquet(out_dir / "monthly.parquet")
    t["counts"].to_parquet(out_dir / "counts.parquet")
    t["beta"].rename("beta").to_frame().to_parquet(out_dir / "beta.parquet")
    for k in STOCK_TIER_KEYS:
        t["holdings"][k]["weights"].to_parquet(out_dir / f"weights_{k}.parquet")
        t["holdings"][k]["returns"].to_parquet(out_dir / f"stock_returns_{k}.parquet")


def load_stock_tiers(out_dir: Path) -> dict | None:
    """The saved stock-level tiers, or None if stage 07 has not built them."""
    if not (out_dir / "monthly.parquet").exists():
        return None
    hold = {k: {"weights": pd.read_parquet(out_dir / f"weights_{k}.parquet"),
                "returns": pd.read_parquet(out_dir / f"stock_returns_{k}.parquet")} for k in STOCK_TIER_KEYS}
    hold["FH"] = hold["FL"]
    return {"daily": pd.read_parquet(out_dir / "daily.parquet"),
            "monthly": pd.read_parquet(out_dir / "monthly.parquet"),
            "counts": pd.read_parquet(out_dir / "counts.parquet"),
            "beta": pd.read_parquet(out_dir / "beta.parquet")["beta"], "holdings": hold}
