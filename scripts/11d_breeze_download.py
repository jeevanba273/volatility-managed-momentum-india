"""Download one-minute bars of expired single-stock futures from ICICI Direct's Breeze API (free with an ICICI
Direct account; read-only use of the historical-data endpoint) for the intraday cost check: the near contract of a
seeded sample of the stocks in the book formed on each month-end (long or short) from 2011 (Breeze's minute history of expired
stock futures starts in 2011), and, with --roll, the near and next contracts of a sample of held stocks on each
roll day. Needs BREEZE_API_KEY, BREEZE_SECRET_KEY and the day's BREEZE_SESSION in the environment.

Breeze allows 5,000 calls a day, so the stage stops after --max-calls and resumes on the next run: every request
is saved to its own file under data/raw/breeze/bars/ (also when it returns no rows) and skipped once saved. A failed
call (an error instead of a list of rows) is not saved, so the next run asks again; --retry-empty requests each
saved empty response once more, because runs before this check saved failed calls as empty. The
data are licensed and not redistributed. Summary: results/nse/breeze_download.json.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from breeze_connect import BreezeConnect

from vmm.data import breeze_plan as BP

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "breeze"
MASTER_URL = "https://directlink.icicidirect.com/NewSecurityMaster/SecurityMaster.zip"


def icici_codes() -> dict[str, str]:
    """NSE symbol -> ICICI stock code, from ICICI's public security master (listed and delisted securities)."""
    path = RAW / "SecurityMaster.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MASTER_URL, path)
    d = pd.read_csv(io.BytesIO(zipfile.ZipFile(path).read("NSEScripMaster.txt")), dtype=str)
    d.columns = [c.strip().strip('"') for c in d.columns]
    d = d.assign(ExchangeCode=d["ExchangeCode"].str.strip(), ShortName=d["ShortName"].str.strip(),
                 Series=d["Series"].str.strip())
    d = d.sort_values("Series", key=lambda s: s.ne("EQ"))  # prefer the ordinary-share series
    return d.drop_duplicates("ExchangeCode").set_index("ExchangeCode")["ShortName"].to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-calls", type=int, default=4700)
    ap.add_argument("--roll", action="store_true", help="also request the roll-day sample")
    ap.add_argument("--retry-empty", action="store_true",
                    help="request each saved empty response once more (older runs saved failed calls as empty)")
    args = ap.parse_args()
    b = BreezeConnect(api_key=os.environ["BREEZE_API_KEY"])
    b.generate_session(api_secret=os.environ["BREEZE_SECRET_KEY"], session_token=os.environ["BREEZE_SESSION"])
    w = pd.read_parquet(ROOT / "data" / "derived" / "stock_tiers" / "weights_F.parquet")
    fut = pd.read_parquet(ROOT / "data" / "derived" / "nse_stock_futures.parquet", columns=["date", "symbol", "expiry"])
    fut = fut[fut["date"] >= "2010-12-01"]
    plan = BP.month_end_requests(w, fut, per_day=25)
    if args.roll:
        plan = pd.concat([plan, BP.roll_requests(w, fut, per_day=10)], ignore_index=True)
    codes = icici_codes()
    calls = saved = empty = failed = retried = recovered = 0
    unmapped = sorted(set(plan["symbol"]) - set(codes))
    for r in plan.itertuples():
        if r.symbol not in codes:
            continue
        path = RAW / "bars" / r.kind / f"{r.date:%Y-%m-%d}_{r.symbol}_{r.expiry:%Y-%m-%d}.parquet"
        retry = args.retry_empty and BP.needs_retry(path)
        if path.exists() and not retry:
            continue
        if calls >= args.max_calls:
            break
        day = f"{r.date:%Y-%m-%d}"
        res = b.get_historical_data_v2(interval="1minute", from_date=f"{day}T09:15:00.000Z",
                                       to_date=f"{day}T15:30:00.000Z", stock_code=codes[r.symbol],
                                       exchange_code="NFO", product_type="futures",
                                       expiry_date=f"{r.expiry:%Y-%m-%d}T07:00:00.000Z", right="others",
                                       strike_price="0")
        calls += 1
        time.sleep(0.65)  # at most 100 calls a minute
        rows = BP.response_rows(res)
        if rows is None:  # a failed call: not saved, so a later run asks again
            failed += 1
            continue
        rows = rows.assign(symbol=r.symbol, kind=r.kind)
        if retry:
            rows = rows.assign(retried=True)
            retried += 1
            recovered += int(len(rows) > 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(path)
        saved += 1
        empty += int(len(rows) == 0)
    done = sum(1 for _ in (RAW / "bars").rglob("*.parquet")) if (RAW / "bars").exists() else 0
    out = {"planned": int(len(plan)), "unmapped_symbols": len(unmapped), "calls_this_run": calls,
           "failed_this_run": failed, "empty_this_run": empty, "retried_this_run": retried,
           "recovered_by_retry": recovered, "saved_total": done, "remaining": int(len(plan)) - done}
    (ROOT / "results" / "nse" / "breeze_download.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
