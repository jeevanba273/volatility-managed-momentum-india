"""NSE corporate actions: parse purpose strings into price-adjustment factors and combine the sources.

NSE's older bhavcopies do not adjust the previous close on an ex-date, so splits, bonuses and consolidations are
taken from the exchange's corporate-actions records. The purpose parsing is adapted from the author's NSE EOD data
downloader (MIT licence); it never returns a silent factor of 1.0 for wording that looks price-affecting.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

_CUR = r'(?:rs|re)\.?\s*'
_NUM = r'(\d+(?:\.\d+)?)'
_SPLIT_RE = re.compile(
    r'(?:f\.?\s?v\.?|face\s*val(?:ue|us)?)\s*(?:split|splt|spl)|sub[\s\-]?division',
    re.I)
# The currency prefix is optional on both sides; "to" may not be the tail of another word ("into"), but no word
# boundary is required after it because NSE writes "Fv Spl-Rs10ToRe1".
_FROM_TO_RE = re.compile(
    r'(?:' + _CUR + r')?' + _NUM + r'[^\d]{0,40}?(?<![a-z])to\s*(?:face\s*value\s*)?(?:'
    + _CUR + r')?' + _NUM,
    re.I)
# Older records write "Fv Rs10tors5" (a face-value change without the word split) and "Bonus1:1".
_FV_CHANGE_RE = re.compile(r'\bf\.?\s?v\.?\s*(?:rs|re)\.?\s*\d', re.I)
_BONUS_RE = re.compile(r'\b(?:bonus|bon)(?![a-z])[^:\d]{0,40}?' + _NUM + r'\s*:\s*' + _NUM, re.I)
_CONSOLIDATION_RE = re.compile(r'consolidat', re.I)
# A demerger moves value to another listed company; NSE's records give no ratio and the demerged company lists
# later, so the stock is given a zero return on the ex-date (see panel.flat_factors).
_ARRANGEMENT_RE = re.compile(r'de-?merger|scheme\s+of\s+arrangement|sch\.?\s+of\s+arngmnt', re.I)
# A rights issue below the market price gives holders a tradable entitlement on the ex-date; its value is not in
# the price data, so the ex-date is also given a zero return.
_RIGHTS_RE = re.compile(r'\brights?\b', re.I)
ZERO_RETURN_KINDS = {"arrangement", "rights"}
# A bonus of debentures, preference shares or DVR stock does not dilute the ordinary share.
_NON_EQUITY_RE = re.compile(r'\b(deb\w*|ncrps|ncds?|pref\w*|dvr)\b', re.I)
PRICE_KINDS = {"split", "bonus", "consolidation", "bonus+split", "bonus+consolidation", "consolidation+split"}


def parse_purpose(purpose: str | None):
    """-> (kind, ratio, note). `ratio` multiplies prices before the ex-date; kind 'none' (ratio 1.0) for actions
    that do not move the price, 'unparseable' (ratio None) for price-affecting wording without a usable ratio."""
    text = (purpose or '').strip()
    if not text:
        return 'none', 1.0, ''
    low = ' '.join(text.lower().split())
    looks_bonus = re.search(r'\b(bonus|bon)(?![a-z])', low) is not None
    looks_split = (re.search(r'\bsplit\b|\bsplt\b|sub[\s\-]?division|consolidat', low) is not None
                   or _FV_CHANGE_RE.search(low) is not None)
    if looks_bonus and _NON_EQUITY_RE.search(low):
        return 'bonus_nonequity', 1.0, 'bonus of a non-equity instrument'
    ratio = 1.0
    kinds = []
    # Clauses combine with '/' and ' and '; the '/-' of 'Rs.10/-' is not a separator.
    for clause in re.split(r'/(?!-)|\s+and\s+', low):
        if _SPLIT_RE.search(clause) or _CONSOLIDATION_RE.search(clause) or _FV_CHANGE_RE.search(clause):
            m = _FROM_TO_RE.search(clause)
            if m:
                a, b = float(m.group(1)), float(m.group(2))
                if a > 0 and b > 0:
                    ratio *= b / a
                    kinds.append('consolidation' if b > a else 'split')
                    continue
            return 'unparseable', None, 'split wording without a from/to face value'
        m = _BONUS_RE.search(clause)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            if a >= 0 and b > 0:
                ratio *= b / (a + b)
                kinds.append('bonus')
    if not kinds:
        if looks_bonus or looks_split:
            return 'unparseable', None, 'price-affecting wording, no ratio found'
        if _ARRANGEMENT_RE.search(low):
            return 'arrangement', 1.0, 'demerger or scheme of arrangement: no ratio in the record'
        if _RIGHTS_RE.search(low):
            return 'rights', 1.0, 'rights issue: the entitlement is not in the price data'
        return 'none', 1.0, ''
    if not (0.001 <= ratio <= 1000):
        return 'unparseable', None, f'ratio {ratio} outside sane bounds'
    return '+'.join(sorted(set(kinds))), round(ratio, 8), ''


def load_actions(json_path, csv_zip_path: Path | None) -> pd.DataFrame:
    """Corporate actions from NSE's corporate-filings API (one JSON file or a list of them, one per window) and,
    optionally, an export in CSV form (inside a zip, already parsed with the same rules): symbol, series, ex_date,
    purpose, kind, ratio."""
    parts = []
    paths = [] if json_path is None else [json_path] if isinstance(json_path, (str, Path)) else list(json_path)
    for path in paths:
        rows = json.loads(Path(path).read_text())
        d = pd.DataFrame(rows)
        parsed = d["subject"].map(parse_purpose)
        parts.append(pd.DataFrame({"symbol": d["symbol"].str.strip(), "series": d["series"].str.strip(),
                                   "ex_date": pd.to_datetime(d["exDate"], format="%d-%b-%Y", errors="coerce"),
                                   "purpose": d["subject"], "kind": parsed.map(lambda x: x[0]),
                                   "ratio": parsed.map(lambda x: x[1])}))
    if csv_zip_path is not None:
        with zipfile.ZipFile(csv_zip_path) as z:
            d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
        parts.append(pd.DataFrame({"symbol": d["symbol"].astype(str).str.strip(),
                                   "series": d["series"].astype(str).str.strip(),
                                   "ex_date": pd.to_datetime(d["ex_date"], format="%d-%b-%Y", errors="coerce"),
                                   "purpose": d["purpose"], "kind": d["kind"],
                                   "ratio": pd.to_numeric(d["ratio"], errors="coerce")}))
    out = pd.concat(parts, ignore_index=True).dropna(subset=["ex_date"])
    return out.drop_duplicates(subset=["symbol", "ex_date", "purpose"]).sort_values(["ex_date", "symbol"])


def price_factors(actions: pd.DataFrame) -> pd.Series:
    """Price-adjustment factor per (symbol, ex_date) for splits, bonuses and consolidations of equity shares."""
    a = actions[actions["kind"].isin(PRICE_KINDS) & actions["ratio"].notna()]
    a = a[a["series"].isin(["EQ", "BE", "BZ", ""]) | a["series"].isna()]
    f = a.groupby(["symbol", "ex_date"])["ratio"].prod()
    f.index = f.index.set_levels(pd.to_datetime(f.index.levels[1]), level=1)
    return f.rename("factor")


def zero_return_dates(actions: pd.DataFrame) -> pd.MultiIndex:
    """(symbol, ex_date) of demergers, schemes of arrangement and rights issues of equity shares: value passed to
    holders that the price data do not show."""
    a = actions[actions["kind"].isin(ZERO_RETURN_KINDS)]
    a = a[a["series"].isin(["EQ", "BE", "BZ", ""]) | a["series"].isna()]
    idx = pd.MultiIndex.from_frame(a[["symbol", "ex_date"]].drop_duplicates(), names=["symbol", "ex_date"])
    return idx.sort_values()


def unparseable(actions: pd.DataFrame) -> pd.DataFrame:
    """Actions whose wording looks price-affecting but has no usable ratio (to be checked against prices)."""
    return actions[actions["kind"] == "unparseable"]


_DIV = re.compile(r"\bdiv(?:idend)?\b(.{0,40}?)(?:\br[se]\.?\s*-?\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*%)",
                  re.IGNORECASE)


def parse_dividend(subject: str | None, face_value) -> float | None:
    """Cash dividend per share, in rupees, from the text of an NSE corporate-action record: the amounts that follow
    each mention of a dividend, written either in rupees ("Rs 2.50 Per Share", "Re 0.50") or as a percentage of
    face value ("30%"). None if the record names no dividend with an amount."""
    if not subject:
        return None
    total, found = 0.0, False
    for m in _DIV.finditer(subject):
        if re.search(r"\bdiv(?:idend)?\b", m.group(1), re.IGNORECASE):
            continue  # the amount belongs to a later mention
        if m.group(2) is not None:
            total += float(m.group(2))
        else:
            fv = pd.to_numeric(face_value, errors="coerce")
            if pd.isna(fv):
                continue
            total += float(m.group(3)) / 100.0 * float(fv)
        found = True
    return total if found else None


def load_dividends(json_paths) -> pd.DataFrame:
    """Cash dividends of ordinary shares (series EQ) from the corporate-filings files: symbol, ex_date, amount
    (rupees per share)."""
    parts = []
    for path in json_paths:
        d = pd.DataFrame(json.loads(Path(path).read_text()))
        amt = [parse_dividend(s, f) for s, f in zip(d["subject"], d.get("faceVal", pd.Series(None, index=d.index)))]
        parts.append(pd.DataFrame({"symbol": d["symbol"].str.strip(), "series": d["series"].str.strip(),
                                   "ex_date": pd.to_datetime(d["exDate"], format="%d-%b-%Y", errors="coerce"),
                                   "subject": d["subject"], "amount": amt}))
    out = pd.concat(parts, ignore_index=True)
    out = out[(out["series"] == "EQ") & out["amount"].notna() & out["ex_date"].notna() & (out["amount"] > 0)]
    return out.drop_duplicates(subset=["symbol", "ex_date", "subject"])[["symbol", "ex_date", "amount"]]


def dividend_yields(cash: pd.DataFrame, dividends: pd.DataFrame, max_days: int = 10, confirm_above: float = 0.10
                    ) -> pd.Series:
    """Dividend yield (amount over the raw previous close) on each stock's first trading day on or after the
    ex-date, within `max_days` calendar days, indexed by (date, symbol); dividends of one stock landing on the
    same day are added. A yield above `confirm_above` is kept only if that day's opening price is at least half
    the yield below the previous close, as a real payout of that size moves the price."""
    cols = ["date", "symbol", "prev_close"] + (["open"] if "open" in cash else [])
    c = cash[cols].sort_values("date")
    d = dividends.sort_values("ex_date").rename(columns={"ex_date": "date"})
    m = pd.merge_asof(d, c.rename(columns={"date": "trade_date"}).assign(date=lambda x: x["trade_date"]),
                      on="date", by="symbol", direction="forward", tolerance=pd.Timedelta(days=max_days))
    m = m.dropna(subset=["trade_date", "prev_close"])
    m = m[m["prev_close"] > 0]
    y = (m["amount"] / m["prev_close"]).groupby([m["trade_date"].rename("date"), m["symbol"]]).sum()
    if (y > confirm_above).any():
        gap = (c.set_index(["date", "symbol"])["open"] / c.set_index(["date", "symbol"])["prev_close"] - 1.0
               if "open" in c else pd.Series(dtype=float))
        g = gap.reindex(y.index)
        y = y[(y <= confirm_above) | (g <= -0.5 * y)]
    return y
