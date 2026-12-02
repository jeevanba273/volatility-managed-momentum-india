"""NSE daily bhavcopies (equity derivatives and cash market) from the public archive.

NSE replaced the legacy per-segment bhavcopies with the UDiFF common bhavcopy on 8 July 2024 (circular 62424), so
the URL and file layout depend on the date. Every stored file is checked against the date it was requested for,
because the archive has occasionally served one day's file at another day's address.
"""
from __future__ import annotations

import datetime as dt
import io
import re
import zipfile

import pandas as pd

ARCHIVE = "https://nsearchives.nseindia.com"
UDIFF_START = dt.date(2024, 7, 8)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/126.0 Safari/537.36",
    "Accept": "*/*",
}


def _mon(d: dt.date) -> str:
    return d.strftime("%b").upper()


def fo_url(d: dt.date) -> str:
    """Equity-derivatives bhavcopy (futures and options) for one trading day."""
    if d >= UDIFF_START:
        return f"{ARCHIVE}/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    return f"{ARCHIVE}/content/historical/DERIVATIVES/{d:%Y}/{_mon(d)}/fo{d:%d}{_mon(d)}{d:%Y}bhav.csv.zip"


def cm_url(d: dt.date) -> str:
    """Cash-market bhavcopy for one trading day."""
    if d >= UDIFF_START:
        return f"{ARCHIVE}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    return f"{ARCHIVE}/content/historical/EQUITIES/{d:%Y}/{_mon(d)}/cm{d:%d}{_mon(d)}{d:%Y}bhav.csv.zip"


def secban_url(d: dt.date) -> str:
    """List of derivative securities in the ban period (open interest above 95% of the market-wide limit)."""
    return f"{ARCHIVE}/archives/fo/sec_ban/fo_secban_{d:%d%m%Y}.csv"


def _read_lenient(raw: bytes) -> pd.DataFrame:
    """Line-by-line reading for the few legacy files pandas rejects: a line holding k complete records is split
    into k rows; lines that are not whole records are dropped."""
    lines = raw.decode("latin-1").splitlines()
    header = [h.strip() for h in lines[0].rstrip(",").split(",")]
    n, rows = len(header), []
    for line in lines[1:]:
        fields = line.rstrip(",").split(",")
        if len(fields) % n == 0:
            rows += [fields[i:i + n] for i in range(0, len(fields), n)]
    return pd.DataFrame(rows, columns=header)


def read_zip_csv(blob: bytes) -> pd.DataFrame:
    """The single CSV inside a bhavcopy zip, with stripped column names and without header lines repeated inside
    the file (some 2003 files are two files joined)."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in the archive, found {z.namelist()}")
        raw = z.read(names[0])
    try:
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except pd.errors.ParserError:
        df = _read_lenient(raw)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
    first = df.columns[0]
    return df[df[first].astype(str).str.strip() != first].reset_index(drop=True)


def _dates(s: pd.Series) -> pd.Series:
    """Legacy bhavcopy dates, written 21-APR-2003 and, in a few files, 14-May-12; anything else is NaT."""
    s = s.astype(str).str.strip()
    four = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    return four.fillna(pd.to_datetime(s, format="%d-%b-%y", errors="coerce"))


def file_date(blob: bytes) -> dt.date:
    """Trading date recorded inside a bhavcopy (TIMESTAMP in legacy files, TradDt in UDiFF files)."""
    df = read_zip_csv(blob)
    if "TradDt" in df.columns:
        vals = pd.to_datetime(df["TradDt"].astype(str).str.strip(), format="%Y-%m-%d")
    elif "TIMESTAMP" in df.columns:
        vals = _dates(df["TIMESTAMP"]).dropna()  # a closing "*Updated" line has no date
    else:
        raise ValueError(f"no date column in {list(df.columns)}")
    days = vals.dt.date.unique()
    if len(days) != 1:
        raise ValueError(f"file holds several dates: {sorted(days)[:3]}")
    return days[0]


def check_date(blob: bytes, requested: dt.date) -> None:
    """Raise if the file is not for the requested trading date."""
    got = file_date(blob)
    if got != requested:
        raise ValueError(f"file date {got} differs from requested date {requested}")


def candidate_days(start: dt.date, end: dt.date, extra: list[dt.date] | None = None) -> list[dt.date]:
    """Weekdays in [start, end] plus known weekend sessions; holidays are found by the archive's 404."""
    days = {start + dt.timedelta(n) for n in range((end - start).days + 1)}
    out = {d for d in days if d.weekday() < 5}
    out |= {d for d in (extra or []) if start <= d <= end}
    return sorted(out)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)


def parse_cash(blob: bytes) -> pd.DataFrame:
    """Cash-market rows: date, symbol, series, open, high, low, close, prev_close (as reported; the older files do
    not adjust it on ex-dates), traded value."""
    d = read_zip_csv(blob)
    if "TradDt" in d.columns:
        out = pd.DataFrame({"date": pd.to_datetime(d.TradDt.astype(str).str.strip(), format="%Y-%m-%d"),
                            "symbol": d.TckrSymb, "series": d.SctySrs, "open": d.OpnPric, "high": d.HghPric,
                            "low": d.LwPric, "close": d.ClsPric, "prev_close": d.PrvsClsgPric, "value": d.TtlTrfVal})
    else:
        out = pd.DataFrame({"date": _dates(d.TIMESTAMP),
                            "symbol": d.SYMBOL, "series": d.SERIES, "open": d.OPEN, "high": d.HIGH, "low": d.LOW,
                            "close": d.CLOSE, "prev_close": d.PREVCLOSE, "value": d.TOTTRDVAL})
    for c in ("symbol", "series"):
        out[c] = out[c].astype(str).str.strip()
    for c in ("open", "high", "low", "close", "prev_close", "value"):
        out[c] = _num(out[c])
    return out.dropna(subset=["date"]).reset_index(drop=True)


def parse_futures(blob: bytes) -> pd.DataFrame:
    """Single-stock futures rows: date, symbol, expiry, high, low, settle price, close, open interest (shares), change
    in open interest, contracts traded. NSE reports the change against the previous day's open interest after any
    corporate-action adjustment, so the two together reveal the exchange's adjustment factor."""
    d = read_zip_csv(blob)
    if "TradDt" in d.columns:
        d = d[d.FinInstrmTp.astype(str).str.strip() == "STF"]
        out = pd.DataFrame({"date": pd.to_datetime(d.TradDt.astype(str).str.strip(), format="%Y-%m-%d"),
                            "symbol": d.TckrSymb,
                            "expiry": pd.to_datetime(d.XpryDt.astype(str).str.strip(), format="%Y-%m-%d"),
                            "high": d.HghPric, "low": d.LwPric, "settle": d.SttlmPric, "close": d.ClsPric, "open_interest": d.OpnIntrst,
                            "chg_oi": d.ChngInOpnIntrst, "contracts": d.TtlTradgVol})
    else:
        d = d[d.INSTRUMENT.astype(str).str.strip() == "FUTSTK"]
        out = pd.DataFrame({"date": _dates(d.TIMESTAMP), "symbol": d.SYMBOL, "expiry": _dates(d.EXPIRY_DT),
                            "high": d.HIGH, "low": d.LOW, "settle": d.SETTLE_PR, "close": d.CLOSE, "open_interest": d.OPEN_INT,
                            "chg_oi": d.CHG_IN_OI, "contracts": d.CONTRACTS})
    out["symbol"] = out["symbol"].astype(str).str.strip()
    for c in ("high", "low", "settle", "close", "open_interest", "chg_oi", "contracts"):
        out[c] = _num(out[c])
    return out.dropna(subset=["date"]).reset_index(drop=True)


def parse_ban(text: str) -> tuple[dt.date, list[str]]:
    """Trade date and symbols of a derivatives ban list ('Nil' when no security is in the ban period)."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    head = next(ln for ln in lines if "trade date" in ln.lower())
    m = re.search(r"(\d{1,2})-([A-Za-z]+)-(\d{4})", head)  # "01-Jan-2008" or "31-March-2009"
    date = dt.datetime.strptime(f"{m.group(1)}-{m.group(2)[:3].title()}-{m.group(3)}", "%d-%b-%Y").date()
    if re.search(r"\bnil\b", head, re.I):
        return date, []
    syms = [ln.split(",")[1].strip() for ln in lines if ln.split(",")[0].strip().isdigit()]
    return date, syms
