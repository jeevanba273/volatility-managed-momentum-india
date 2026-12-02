"""Stock-level daily panels from NSE bhavcopies: corporate-action-adjusted returns and futures returns.

A price-adjustment factor (0.5 for a 1:1 bonus or a 2-for-1 split) turns the raw closes into returns,
close(t) / (close(t-1) * factor(t)) - 1. The older cash bhavcopies do not adjust the previous close on an ex-date, so
the factors come from, in order of precedence: the exchange's own futures adjustment, read from the open interest
and its reported change (for stocks with futures); a zero return on demerger ex-dates; NSE's split, bonus and
consolidation records, kept when the day's opening gap confirms them; and, before 2006, when the records are
incomplete, opening gaps that match a standard split or bonus ratio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL = 1e-6


def _sorted(cash: pd.DataFrame) -> pd.DataFrame:
    return cash.sort_values(["symbol", "date"]).reset_index(drop=True)


def adjustment_factors(cash: pd.DataFrame) -> pd.Series:
    """Factor prev_close(t) / close(t-1) for each (symbol, date) where it differs from one."""
    c = _sorted(cash)
    last = c.groupby("symbol")["close"].shift(1)
    f = c["prev_close"] / last
    keep = last.notna() & (f - 1.0).abs().gt(TOL)
    out = pd.Series(f[keep].to_numpy(), index=pd.MultiIndex.from_frame(c.loc[keep, ["symbol", "date"]]),
                    name="factor")
    return out.sort_index()


def daily_returns(cash: pd.DataFrame, factors: pd.Series | None = None) -> pd.Series:
    """Daily price return, indexed by (symbol, date).

    With corporate-action `factors` (per symbol and ex-date): close(t) / (close(t-1) * factor(t)) - 1, which is
    right whether or not the file adjusted its previous close. Without them: close / NSE's previous close - 1."""
    c = _sorted(cash)
    idx = pd.MultiIndex.from_frame(c[["symbol", "date"]])
    if factors is None:
        r = c["close"] / c["prev_close"] - 1.0
    else:
        last = c.groupby("symbol")["close"].shift(1)
        f = pd.Series(factors.reindex(idx).fillna(1.0).to_numpy(), index=c.index)
        r = c["close"] / (last * f) - 1.0
    return pd.Series(r.to_numpy(), index=idx, name="ret")


# common splits and bonuses: 1:1, 1:2, 2:1, 3:2, 3:1, 4:1 or 5-for-1, 5:1, 10-for-1
STANDARD_RATIOS = (0.5, 2 / 3, 1 / 3, 0.4, 0.25, 0.2, 1 / 6, 0.1)


def detect_factors(cash: pd.DataFrame, ratios=STANDARD_RATIOS, max_ratio: float = 0.70,
                   tol: float = 0.05) -> pd.Series:
    """Likely split or bonus ex-dates where no record exists: the day opens at least 30% below the previous close,
    within `tol` of a standard ratio. The opening price is set in the pre-open auction, so on an ex-date it sits at
    the adjusted previous close, while a crash rarely opens at exactly a split ratio. Checked against the
    exchange's own futures adjustments (data appendix)."""
    c = _sorted(cash)
    last = c.groupby("symbol")["close"].shift(1)
    rel = c["open"] / last
    rows = {}
    for i in np.flatnonzero((rel <= max_ratio).to_numpy()):
        q = min(ratios, key=lambda x: abs(rel.iloc[i] / x - 1.0))
        if abs(rel.iloc[i] / q - 1.0) <= tol:
            rows[(c.at[i, "symbol"], c.at[i, "date"])] = q
    out = pd.Series(rows, dtype=float, name="factor")
    out.index = (pd.MultiIndex.from_tuples(out.index, names=["symbol", "ex_date"]) if len(out)
                 else pd.MultiIndex.from_tuples([], names=["symbol", "ex_date"]))
    return out


def _named(s: pd.Series) -> pd.Series:
    s = s.copy()
    s.index = s.index.set_names(["symbol", "date"])
    return s


def futures_factors(fut: pd.DataFrame, calendar, tol: float = 1e-3, agree: float = 0.005) -> pd.Series:
    """NSE's price-adjustment factor for each (symbol, date) whose futures had open interest on the previous trading
    day: open interest then / (open interest now - change in open interest). NSE reports the change against the
    adjusted previous open interest, so this is 1/2 on every contract the day a 1:1 bonus goes ex and exactly 1.0
    on a day without an adjustment, however far the price moved.

    A day counts as observed only if every contract with open interest gives the same factor (within `agree`) and,
    for an adjustment, the factor explains the move in the futures price (the adjusted move is smaller than the raw
    one): some early files report changes in open interest that do not match the open interest itself. Days that
    fail, and days whose previous trading day is missing from the futures file, are left out."""
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Index(calendar)).unique()))
    prev_day = pd.Series(cal[:-1], index=cal[1:])
    now = fut[["symbol", "expiry", "date", "open_interest", "chg_oi", "settle"]]
    now = now.assign(prev=now["date"].map(prev_day))
    before = fut[["symbol", "expiry", "date", "open_interest", "settle"]].rename(
        columns={"date": "prev", "open_interest": "oi_prev", "settle": "settle_prev"})
    m = now.merge(before, on=["symbol", "expiry", "prev"], how="inner")
    m = m[(m["oi_prev"] > 0) & ((m["open_interest"] - m["chg_oi"]) > 0)]
    m = m.assign(f=m["oi_prev"] / (m["open_interest"] - m["chg_oi"]))
    spread = m.groupby(["symbol", "date"])["f"].agg(lambda x: x.max() / x.min() - 1.0)
    m = m.sort_values("oi_prev").drop_duplicates(["symbol", "date"], keep="last").set_index(["symbol", "date"])
    f = m["f"].where((m["f"] - 1.0).abs() > tol, 1.0)
    move = np.log(m["settle"] / m["settle_prev"])
    explains = (move - np.log(f)).abs() < move.abs()
    ok = (spread.reindex(f.index) <= agree) & ((f == 1.0) | explains)
    return f[ok].rename("factor").sort_index()


def _with_previous_day(fut: pd.DataFrame, calendar) -> pd.DataFrame:
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Index(calendar)).unique()))
    prev_day = pd.Series(cal[:-1], index=cal[1:])
    now = fut[["symbol", "expiry", "date", "open_interest", "chg_oi"]]
    now = now.assign(prev=now["date"].map(prev_day))
    before = fut[["symbol", "expiry", "date", "open_interest"]].rename(columns={"date": "prev",
                                                                               "open_interest": "oi_prev"})
    m = now.merge(before, on=["symbol", "expiry", "prev"], how="inner")
    return m[m["oi_prev"] > 0]


def futures_resets(fut: pd.DataFrame, calendar) -> pd.MultiIndex:
    """(symbol, date) on which NSE restarted a stock's futures: every contract that had open interest the day
    before reports a change in open interest equal to its whole open interest. This is how the exchange handled
    demergers, which have no fixed ratio."""
    m = _with_previous_day(fut, calendar)
    reset = ((m["open_interest"] - m["chg_oi"]).abs() < 0.5).groupby([m["symbol"], m["date"]]).all()
    return reset[reset].index.set_names(["symbol", "date"])


def flat_factors(cash: pd.DataFrame, days: pd.MultiIndex) -> pd.Series:
    """Factor close(t) / close(t-1) for the given (symbol, date), which sets the day's return to zero. Used on
    demerger ex-dates: the value moved to the demerged company is not observed until it lists, and the opening
    price in the file can predate the demerger price, so one day's return is given up instead."""
    c = _sorted(cash)
    last = c.groupby("symbol")["close"].shift(1)
    f = pd.Series((c["close"] / last).to_numpy(), index=pd.MultiIndex.from_frame(c[["symbol", "date"]]))
    out = f.reindex(pd.MultiIndex.from_tuples(list(days), names=["symbol", "date"])).dropna()
    return out.rename("factor")


def confirmed_by_open(factors: pd.Series, cash: pd.DataFrame) -> pd.Series:
    """The (symbol, date) factors that explain the day's opening gap: the open is closer to the adjusted previous
    close than to the raw one. A record whose stock opened near its previous close did not go ex that day."""
    c = _sorted(cash)
    last = c.groupby("symbol")["close"].shift(1)
    gap = pd.Series(np.log((c["open"] / last).to_numpy()), index=pd.MultiIndex.from_frame(c[["symbol", "date"]]))
    g = gap.reindex(_named(factors).index)
    keep = (g - np.log(factors.to_numpy())).abs().to_numpy() < g.abs().to_numpy()
    return factors[keep]


def align_to_trading_days(factors: pd.Series, cash: pd.DataFrame, max_days: int = 10) -> pd.Series:
    """Move each (symbol, ex_date) factor to the stock's first trading day on or after the ex-date (records
    sometimes fall on a holiday); factors landing on the same day multiply. A factor with no trading day within
    `max_days` calendar days is dropped."""
    rec = factors.rename("factor").reset_index()
    rec.columns = ["symbol", "ex_date", "factor"]
    days = cash[["symbol", "date"]].drop_duplicates().sort_values("date")
    m = pd.merge_asof(rec.sort_values("ex_date"), days, left_on="ex_date", right_on="date", by="symbol",
                      direction="forward", tolerance=pd.Timedelta(days=max_days))
    m = m.dropna(subset=["date"])
    return m.groupby(["symbol", "date"])["factor"].prod().rename("factor")


def combine_factors(futures_f: pd.Series, records: pd.Series, detected: pd.Series, detect_before: pd.Timestamp,
                    near_days: int = 3, demergers: pd.Series | None = None) -> pd.DataFrame:
    """One price-adjustment factor per (symbol, date): the exchange's futures adjustment where it shows one;
    otherwise the zero-return factor of a demerger (`demergers`, from `flat_factors`); otherwise the recorded split,
    bonus or consolidation (records should first pass `confirmed_by_open`); otherwise, before `detect_before`, a
    detected standard ratio on a day without futures data and with no other adjustment within `near_days` days.
    From late 2016 NSE sometimes reports the change in open interest against the unadjusted figure, so a futures
    factor of 1.0 does not rule out a recorded adjustment."""
    futures_f, records, detected = _named(futures_f), _named(records), _named(detected)
    demergers = (_named(demergers) if demergers is not None
                 else pd.Series(dtype=float, index=futures_f.index[:0]))
    observed = futures_f.index
    fut = futures_f[futures_f != 1.0]
    dem = demergers[~demergers.index.isin(fut.index)]
    rec = records[~records.index.isin(fut.index) & ~records.index.isin(dem.index)]
    known = pd.concat([records, fut, dem]).index
    near = pd.Series(known.get_level_values(1), index=known.get_level_values(0))
    near = {s: g.to_numpy(dtype="datetime64[ns]") for s, g in near.groupby(level=0)}
    det = detected[(detected.index.get_level_values(1) < detect_before) & ~detected.index.isin(observed)]
    window = np.timedelta64(near_days, "D")
    keep = [not (np.abs(near[s] - np.datetime64(d, "ns")) <= window).any() if s in near else True
            for s, d in det.index]
    det = det[np.asarray(keep, dtype=bool)]
    parts = [fut.to_frame("factor").assign(source="futures"), dem.to_frame("factor").assign(source="zero_return"),
             rec.to_frame("factor").assign(source="record"), det.to_frame("factor").assign(source="detected")]
    return pd.concat(parts).reset_index()


def futures_return(fut: pd.DataFrame, symbol: str, expiry: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp,
                   factors: pd.Series) -> float:
    """Return of one futures contract from the settle price on `start` to the settle price on `end`, with price
    jumps from corporate actions in (start, end] removed."""
    f = fut[(fut.symbol == symbol) & (fut.expiry == expiry)].set_index("date")["settle"]
    if start not in f.index or end not in f.index:
        return np.nan
    adj = 1.0
    if symbol in factors.index.get_level_values(0):
        s = factors.loc[symbol]
        adj = float(np.prod(s[(s.index > start) & (s.index <= end)].to_numpy()))
    return float(f.loc[end] / (f.loc[start] * adj) - 1.0)


def cross_check(factors: pd.Series, corp_actions: pd.DataFrame, rel_tol: float = 0.02) -> pd.DataFrame:
    """Compare corporate-action ratios with the factor implied by the bhavcopy on each ex-date."""
    rows = []
    for r in corp_actions.itertuples():
        key = (r.symbol, pd.Timestamp(r.ex_date))
        if key in factors.index:
            got = float(factors.loc[key])
            status = "match" if abs(got / r.ratio - 1.0) <= rel_tol else "mismatch"
        else:
            got, status = np.nan, "no price adjustment seen"
        rows.append({"symbol": r.symbol, "ex_date": pd.Timestamp(r.ex_date), "ratio": r.ratio, "implied": got,
                     "status": status})
    return pd.DataFrame(rows)
