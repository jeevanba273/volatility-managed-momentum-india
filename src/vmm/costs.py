"""Trading-cost model: scenario one-way costs per tier, floored by the statutory charges in force on each date.

The statutory schedule (configs/cost_schedule.csv) lists every effective-dated rate with its primary source.
A one-way cost is the average of the buy-side and sell-side charges per unit traded.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["effective_date", "instrument", "side", "charge", "rate", "source", "confidence"]
INSTRUMENT = {"tier1": "equity_delivery", "tier2": "equity_futures", "tier3_long": "equity_delivery",
              "tier3_hedged": "equity_delivery", "F": "equity_futures", "FL": "equity_delivery",
              "FH": "equity_delivery"}
SCENARIO_KEY = {"tier1": "tier1", "tier2": "tier2", "tier3_long": "tier3", "tier3_hedged": "tier3",
                "F": "tierF", "FL": "tier3", "FH": "tier3"}


def cost_schedule(path: Path) -> pd.DataFrame:
    s = pd.read_csv(path)
    if list(s.columns) != COLUMNS:
        raise ValueError(f"cost schedule columns must be {COLUMNS}, got {list(s.columns)}")
    s["effective_date"] = pd.to_datetime(s["effective_date"])
    return s.sort_values("effective_date").reset_index(drop=True)


def statutory_one_way(schedule: pd.DataFrame, date: pd.Timestamp, instrument: str) -> float:
    """Average of buy and sell statutory charges in force on `date` for the instrument."""
    s = schedule[(schedule.instrument == instrument) & (schedule.effective_date <= date)]
    if s.empty:
        return 0.0
    latest = s.groupby(["charge", "side"], as_index=False).last()
    buy = latest[latest.side.isin(["buy", "both"])].rate.sum()
    sell = latest[latest.side.isin(["sell", "both"])].rate.sum()
    return float((buy + sell) / 2.0)


def one_way_cost(tier: str, scenario: str, date: pd.Timestamp, scenarios: dict, schedule: pd.DataFrame,
                 combine: str = "max") -> float:
    """Scenario cost for the tier, never below the statutory charges in force on that date ("max"), or the two
    added together ("add", for a scenario cost that excludes taxes)."""
    scen = float(scenarios[SCENARIO_KEY[tier]][scenario])
    stat = statutory_one_way(schedule, date, INSTRUMENT[tier])
    return scen + stat if combine == "add" else max(scen, stat)


def cost_series(tier: str, scenario: str, months: pd.DatetimeIndex, scenarios: dict,
                schedule: pd.DataFrame, combine: str = "max") -> pd.Series:
    """One-way cost for the trades that set each month's position, made at the close of the previous month."""
    trade = [t - pd.offsets.MonthEnd(1) for t in months]
    return pd.Series([one_way_cost(tier, scenario, d, scenarios, schedule, combine) for d in trade], index=months)


def with_measured_spread(statutory: pd.Series, half: pd.Series, fallback: pd.Series) -> pd.Series:
    """Monthly one-way cost: the statutory charges plus the measured half-spread in months with a measurement, and
    the fallback cost in months without one."""
    return (statutory + half.reindex(statutory.index)).fillna(fallback.reindex(statutory.index))


def roll_series(scenario: str, months: pd.DatetimeIndex, roll_scenarios: dict,
                schedule: pd.DataFrame | None) -> pd.Series:
    """Cost per unit of futures notional rolled, never below the statutory futures charges at the roll date."""
    scen = float(roll_scenarios[scenario])
    if schedule is None:
        return pd.Series(scen, index=months)
    trade = [t - pd.offsets.MonthEnd(1) for t in months]
    return pd.Series([max(scen, statutory_one_way(schedule, d, "equity_futures")) for d in trade], index=months)
