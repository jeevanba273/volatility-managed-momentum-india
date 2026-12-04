"""Download one-minute bars from Kite Connect for the intraday cost checks (read-only; needs KITE_API_KEY and
today's KITE_ACCESS_TOKEN in the environment, and a Kite Connect subscription):

1. every live single-stock futures contract, from 1 September 2026 or its listing, to today;
2. the cash stock behind each of them over the same days;
3. the 2016-2025 cash history of stocks held in tier F that the folder KITE_1M_DIR (if set) does not hold.

Bars are licensed data and are saved under data/raw/kite/ (not redistributed). Files already present are skipped,
so the stage can be resumed. Kite keeps minute bars of futures only while a contract is live, so the futures part
reproduces the paper's numbers only when run before the contracts expire; the files used are listed in
results/nse/kite_download.json.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import pandas as pd
from kiteconnect import KiteConnect

from vmm.data import kite_download as KD

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kite"
START_RECENT = dt.date(2026, 9, 1)


def main() -> None:
    kite = KiteConnect(api_key=os.environ["KITE_API_KEY"])
    kite.set_access_token(os.environ["KITE_ACCESS_TOKEN"])
    today = dt.date.today()
    futs = KD.stock_futures(kite.instruments("NFO"))
    cash = {i["tradingsymbol"]: i for i in kite.instruments("NSE") if i.get("instrument_type") == "EQ"}
    meta = pd.DataFrame([{k: i[k] for k in ("tradingsymbol", "name", "expiry", "lot_size", "instrument_token")}
                         for i in futs])
    KD.save(meta, RAW / "futures_instruments.parquet")
    done = {"futures": 0, "cash_recent": 0, "cash_history": 0}
    for i in futs:
        path = RAW / "futures" / f"{i['tradingsymbol']}.parquet"
        if not path.exists():
            KD.save(KD.minute_bars(kite, i["instrument_token"], START_RECENT, today), path)
        done["futures"] += 1
    for name in sorted({i["name"] for i in futs}):
        path = RAW / "cash_recent" / f"{name}.parquet"
        if name in cash and not path.exists():
            KD.save(KD.minute_bars(kite, cash[name]["instrument_token"], START_RECENT, today), path)
        done["cash_recent"] += int(name in cash)
    w = pd.read_parquet(ROOT / "data" / "derived" / "stock_tiers" / "weights_F.parquet").loc["2016-01":"2025-12"]
    held = sorted(w.columns[w.ne(0.0).any()])
    have = {p.stem for p in Path(os.environ.get("KITE_1M_DIR", "")).glob("*.parquet")} if os.environ.get(
        "KITE_1M_DIR") else set()
    missing = [s for s in held if s not in have and s in cash]
    for s in missing:
        path = RAW / "cash_history" / f"{s}.parquet"
        if not path.exists():
            KD.save(KD.minute_bars(kite, cash[s]["instrument_token"], dt.date(2016, 1, 1), dt.date(2025, 12, 31)), path)
        done["cash_history"] += 1
    out = done | {"date": today.isoformat(), "stock_futures_contracts": len(futs),
                  "held_2016_2025": len(held), "held_not_in_kite_1m_dir": len([s for s in held if s not in have]),
                  "of_which_listed_on_kite_now": len(missing)}
    (ROOT / "results" / "nse" / "kite_download.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
