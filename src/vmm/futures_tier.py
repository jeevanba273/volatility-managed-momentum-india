"""Stock-level momentum tiers built from NSE files.

Universe at month-end t-1: stocks with a futures contract that lasts through the end of month t (point in time, so
stocks later dropped from the derivatives segment count while they had futures). Signal: the stock's adjusted cash
return over months t-12 to t-2, with at least 10 of the 11 months traded. Legs: top and bottom 30% by signal,
equal-weighted, bought at month-end t-1 and held for the month; a stock in the derivatives ban period on the
formation day cannot enter a leg (one already in it may stay).

F   long-short in single-stock futures: each leg buys the near-month contract (expiring in month t) at its settle
    price at month-end t-1 and rolls into the next contract at the settle price of the trading day before expiry,
    where both are liquid (stock futures settle by delivery from 2018-19, so positions are rolled, not left to
    expire). This is an excess return: the margin earns the cash rate.
FL  the same winners held in the cash market, minus the cash rate.
FH  FL minus beta times the Nifty futures excess return, beta estimated on FL's own past daily returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vmm.data import panel
from vmm.tiers import _compound, rolling_beta


def _factor_series(factors: pd.Series) -> pd.Series:
    f = factors.copy()
    f.index = f.index.set_names(["symbol", "date"])
    return f.groupby(level=[0, 1]).prod()


def month_end_prices(cash: pd.DataFrame, factors: pd.Series) -> pd.DataFrame:
    """Adjusted price level (1 on the stock's first day) on the last trading day of each month, indexed by
    calendar month-end, one column per stock; NaN in months without a trade."""
    r = panel.daily_returns(cash, _factor_series(factors)).rename("ret").reset_index()
    r["lvl"] = (1.0 + r["ret"].fillna(0.0)).groupby(r["symbol"]).cumprod()
    r["month"] = r["date"] + pd.offsets.MonthEnd(0)
    return r.groupby(["month", "symbol"])["lvl"].last().unstack().sort_index()


def momentum_signal(prices_m: pd.DataFrame, min_months: int = 10) -> pd.DataFrame:
    """Return over months f-11 to f-1 for a portfolio formed at the end of month f (row f), skipping month f;
    NaN unless the stock traded in at least `min_months` of those 11 months."""
    full = pd.date_range(prices_m.index.min(), prices_m.index.max(), freq="ME")
    P = prices_m.reindex(full)
    Pf = P.ffill()
    traded = P.notna().astype(float).shift(1).rolling(11, min_periods=11).sum()
    sig = Pf.shift(1) / Pf.shift(12) - 1.0
    return sig.where(traded >= min_months)


def near_next(fut: pd.DataFrame, day: pd.Timestamp, month_end: pd.Timestamp) -> pd.DataFrame:
    """For each stock trading futures on `day`: the near contract (expiring after `day`, by `month_end`) and the
    next one (the first expiring after `month_end`). Stocks without both are leaving the derivatives segment."""
    d = fut[(fut["date"] == day) & (fut["expiry"] > day)]
    near = d[d["expiry"] <= month_end].groupby("symbol")["expiry"].min()
    nxt = d[d["expiry"] > month_end].groupby("symbol")["expiry"].min()
    return pd.concat({"near": near, "next": nxt}, axis=1).dropna()


def roll_day(days: pd.DatetimeIndex, expiry: pd.Timestamp) -> pd.Timestamp:
    """The last trading day before the near contract expires."""
    return days[days < expiry][-1]


def form_legs(signal: pd.Series, frac: float = 0.3, banned=frozenset(), previous: dict | None = None) -> dict:
    """Winners (top `frac` by signal) and losers (bottom `frac`); banned stocks enter only if already in the leg."""
    s = signal.dropna()
    pct = s.rank(pct=True)
    prev = previous or {"W": [], "L": []}
    legs = {"W": pct.index[pct > 1.0 - frac], "L": pct.index[pct <= frac]}
    return {k: sorted(x for x in v if x not in banned or x in prev.get(k, [])) for k, v in legs.items()}


def buy_and_hold(r: pd.DataFrame, weights: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
    """Buy-and-hold leg from daily returns (days x stocks; a missing return is a day without a price change),
    equal-weighted unless `weights` (summing to one) are given: the leg's daily return and each stock's return
    over the period."""
    g = (1.0 + r.fillna(0.0)).cumprod()
    if g.shape[1] == 0:
        return pd.Series(np.nan, index=r.index), pd.Series(dtype=float)
    v = g.mean(axis=1) if weights is None else g.mul(weights.reindex(g.columns), axis=1).sum(axis=1)
    daily = v / v.shift(1, fill_value=1.0) - 1.0
    return daily, g.iloc[-1] - 1.0


def contract_returns(fut: pd.DataFrame, held: dict, factors: pd.Series) -> pd.DataFrame:
    """Daily returns of the held contract of each stock (days x stocks) from its settle price, net of
    corporate-action adjustments. Days without a valid settle price carry the last one, so the move over a gap is
    counted on the next valid day and a contract that stops trading is held at its last price."""
    key = pd.Series(held, dtype="datetime64[ns]")
    sub = fut[fut["symbol"].isin(key.index)]
    sub = sub[sub["expiry"].to_numpy() == key.reindex(sub["symbol"]).to_numpy()]
    S = sub.pivot_table(index="date", columns="symbol", values="settle", aggfunc="last").sort_index()
    f = _factor_series(factors)
    f = f[f.index.get_level_values(0).isin(S.columns)]
    F = (f.unstack(level=0).reindex(index=S.index, columns=S.columns).fillna(1.0) if len(f)
         else pd.DataFrame(1.0, index=S.index, columns=S.columns))
    A = (S.where(S > 0) / F.cumprod()).ffill()
    return A / A.shift(1) - 1.0


def _leg_weights(names: list, size: pd.Series | None) -> pd.Series:
    """Equal weights, or weights proportional to `size` (equal if no stock in the leg has a size)."""
    if not names:
        return pd.Series(dtype=float)
    v = None if size is None else size.reindex(names).fillna(0.0)
    if v is None or v.sum() <= 0:
        return pd.Series(1.0 / len(names), index=names)
    return v / v.sum()


def rolled_returns(fut: pd.DataFrame, contracts: pd.DataFrame, days: pd.DatetimeIndex, rday: pd.Timestamp,
                   factors: pd.Series) -> pd.DataFrame:
    """Daily returns after days[0]: the near contract up to the roll day, the next contract after it."""
    near = contract_returns(fut, contracts["near"].to_dict(), factors).reindex(days)
    nxt = contract_returns(fut, contracts["next"].to_dict(), factors).reindex(days)
    return pd.concat([near.loc[days[0]:rday].iloc[1:], nxt.loc[rday:days[-1]].iloc[1:]])


def build(cash: pd.DataFrame, fut: pd.DataFrame, factors: pd.Series, ban: pd.DataFrame, rf_daily: pd.Series,
          market_excess_daily: pd.Series, start: str, end: str, frac: float = 0.3, min_months: int = 10,
          beta_window: int = 252, weighting: str = "equal", ban_on_roll: bool = False,
          dividend_yields: pd.Series | None = None) -> dict:
    """Monthly and daily excess returns of tiers F, FL and FH, each month's holdings (weights per unit of
    exposure and the stocks' returns over the month) and the number of stocks behind them. Legs are
    equal-weighted, or with weighting="value" weighted by the stock's average daily traded value in the formation
    month (the bhavcopies carry no market capitalisation). With ban_on_roll, a held stock in the ban period on the
    roll day cannot open the next contract: its futures position is closed at the roll and earns nothing (cash)
    for the rest of the month, and it is not treated as held at the next formation. With dividend_yields
    (indexed by date and symbol), the cash returns of tiers FL and FH include dividends on their ex-dates; futures
    prices already reflect expected dividends, so tier F is unchanged."""
    if weighting not in ("equal", "value"):
        raise ValueError(f"unknown weighting {weighting!r}")
    fo_syms = set(fut["symbol"].unique())
    cash = cash[cash["symbol"].isin(fo_syms)]
    size_m = None
    if weighting == "value":
        size_m = cash.assign(month=cash["date"] + pd.offsets.MonthEnd(0)).groupby(["month", "symbol"])["value"]
        size_m = size_m.mean().unstack()
    sig = momentum_signal(month_end_prices(cash, factors), min_months)
    r_cash = panel.daily_returns(cash, _factor_series(factors)).unstack(level=0).sort_index()
    if dividend_yields is not None and len(dividend_yields):
        Y = dividend_yields.unstack().reindex(index=r_cash.index, columns=r_cash.columns)
        r_cash = r_cash + Y.fillna(0.0)
    fut = fut.sort_values("date").reset_index(drop=True)
    fdays = pd.DatetimeIndex(fut["date"].unique()).sort_values()
    ban_by_day = ban.groupby("date")["symbol"].apply(set).to_dict() if len(ban) else {}
    rf_m = _compound(rf_daily)
    fut_ex_m = _compound(market_excess_daily + rf_daily) - rf_m

    daily = {"F": [], "FL": []}
    monthly, counts = {}, {}
    hold = {k: {"weights": {}, "returns": {}} for k in ("F", "FL")}
    prev = {"W": [], "L": []}
    for t in pd.period_range(start, end, freq="M"):
        me_t = t.to_timestamp(how="end").normalize()
        me_prev = (t - 1).to_timestamp(how="end").normalize()
        before = fdays[(fdays <= me_prev) & (fdays > me_prev - pd.offsets.MonthBegin(1))]
        during = fdays[(fdays > me_prev) & (fdays <= me_t)]
        if len(before) == 0 or len(during) == 0 or me_prev not in sig.index:
            continue
        day0, day1 = before[-1], during[-1]
        lo, hi = fdays.searchsorted(day0), fdays.searchsorted(day1, side="right")
        window = fut.iloc[fut["date"].searchsorted(day0): fut["date"].searchsorted(day1, side="right")]
        contracts = near_next(window, day0, me_t)
        s = sig.loc[me_prev].reindex(contracts.index).dropna()
        banned = ban_by_day.get(day0, set())
        legs = form_legs(s, frac, banned, prev)
        unbanned = form_legs(s, frac)
        blocked = len(set(unbanned["W"] + unbanned["L"]) - set(legs["W"] + legs["L"]))
        at0 = window[window["date"] == day0]
        at0 = at0[at0["expiry"].to_numpy() == contracts["near"].reindex(at0["symbol"]).to_numpy()]
        priced = set(at0.loc[at0["settle"] > 0, "symbol"])  # the contract can be bought at a settle price
        W = [x for x in legs["W"] if x in priced]
        L = [x for x in legs["L"] if x in priced]
        days_t = fdays[lo:hi]
        rday = roll_day(days_t, contracts.loc[W + L, "near"].min()) if W + L else day1
        rF = rolled_returns(window, contracts.loc[W + L], days_t, rday, factors)
        banned_roll = sorted(set(W + L) & ban_by_day.get(rday, set()))
        if ban_on_roll and banned_roll:
            rF.loc[rF.index > rday, banned_roll] = 0.0
        rc = r_cash.loc[(r_cash.index > day0) & (r_cash.index <= day1)]
        c0 = r_cash.index[r_cash.index <= day0]
        traded0 = r_cash.loc[c0[-1]] if len(c0) and (day0 - c0[-1]).days <= 3 else pd.Series(dtype=float)
        Wc = [x for x in W if pd.notna(traded0.get(x, np.nan))]  # the stock traded in cash on the formation day
        size = size_m.loc[me_prev] if size_m is not None and me_prev in size_m.index else None
        wW, wL, wC = _leg_weights(W, size), _leg_weights(L, size), _leg_weights(Wc, size)
        dW, mW = buy_and_hold(rF.reindex(columns=W), wW if len(W) else None)
        dL, mL = buy_and_hold(rF.reindex(columns=L), wL if len(L) else None)
        dC, mC = buy_and_hold(rc.reindex(columns=Wc), wC if len(Wc) else None)
        rf_d = rf_daily.reindex(dC.index).fillna(0.0)
        daily["F"].append(dW - dL)
        daily["FL"].append(dC - rf_d)
        monthly[me_t] = {"F": float((wW * mW).sum() - (wL * mL).sum()) if len(W) and len(L) else np.nan,
                         "FL": float((wC * mC).sum()) - float(rf_m.get(me_t, np.nan)) if len(Wc) else np.nan}
        hold["F"]["weights"][me_t] = pd.concat([wW, -wL])
        hold["F"]["returns"][me_t] = pd.concat([mW, mL])
        hold["FL"]["weights"][me_t] = wC
        hold["FL"]["returns"][me_t] = mC
        counts[me_t] = {"with_futures": int(len(contracts)), "universe": int(len(s)), "winners": len(W),
                        "losers": len(L), "kept_out_by_ban": blocked, "held_banned_on_roll_day": len(banned_roll),
                        "cash_winners": len(Wc), "roll_day": rday}
        closed = set(banned_roll) if ban_on_roll else set()
        prev = {"W": [x for x in W if x not in closed], "L": [x for x in L if x not in closed]}

    d = pd.DataFrame({k: pd.concat(v) for k, v in daily.items()}).sort_index()
    m = pd.DataFrame.from_dict(monthly, orient="index").sort_index()
    beta = rolling_beta(d["FL"].dropna(), market_excess_daily, beta_window)
    m["FH"] = m["FL"] - beta.reindex(m.index) * fut_ex_m.reindex(m.index)
    month_of = d.index.to_period("M").to_timestamp(how="end").normalize()
    d["FH"] = d["FL"] - beta.reindex(month_of).to_numpy() * market_excess_daily.reindex(d.index).to_numpy()
    holdings = {k: {"weights": pd.DataFrame(v["weights"]).T.sort_index().fillna(0.0),
                    "returns": pd.DataFrame(v["returns"]).T.sort_index()} for k, v in hold.items()}
    holdings["FH"] = holdings["FL"]
    return {"daily": d, "monthly": m, "holdings": holdings, "counts": pd.DataFrame(counts).T.sort_index(),
            "beta": beta}


def leg_returns(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Monthly return of the long leg ("winners") and minus the return of the short leg ("losers", the short side's
    contribution), from holdings; the two add up to the long-short return."""
    r = returns.reindex_like(weights)
    return pd.DataFrame({"winners": (weights.clip(lower=0) * r).sum(axis=1),
                         "losers": (weights.clip(upper=0) * r).sum(axis=1)})

