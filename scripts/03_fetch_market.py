"""Fetch the market series used by the study and check them against data/manifest.json.

- India VIX daily history (NSE index, retrieved from Yahoo Finance ticker ^INDIAVIX) -> data/raw/market/india_vix.csv
- Nifty 50 and Nifty200 Momentum 30 total-return indices from niftyindices.com, fetched one calendar year per
  request -> data/raw/market/nifty50_tri.csv and nifty200_momentum30_tri.csv.
A file already on disk that matches its recorded checksum is reused. A failed download stops the run, and a
download that differs from the recorded checksum stops it too unless VMM_ACCEPT_NEW_DATA=1 is set.
"""
from __future__ import annotations

import datetime as dt
import os
import json
from pathlib import Path

from vmm.data import iima

ROOT = Path(__file__).resolve().parents[1]
MARKET = ROOT / "data" / "raw" / "market"
TRI = {  # file -> (index name on niftyindices.com, first year, last year)
    "nifty50_tri.csv": ("NIFTY 50", 1999, 2025),
    "nifty200_momentum30_tri.csv": ("NIFTY200 MOMENTUM 30", 2005, 2025),
}


def fetch_vix() -> Path:
    import yfinance as yf

    d = yf.download("^INDIAVIX", start="2008-01-01", end="2026-01-01", progress=False, auto_adjust=False)
    d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
    out = MARKET / "india_vix.csv"
    d.reset_index()[["Date", "Open", "High", "Low", "Close"]].to_csv(out, index=False, date_format="%Y-%m-%d")
    return out


def ensure(name: str, path: Path, fetch, manifest: dict, meta: dict) -> None:
    """Use the file on disk if it matches the manifest; otherwise download it and check it against the manifest.

    A download that differs from the recorded checksum stops the run (the provider may have revised its history,
    and the results would no longer match the paper) unless VMM_ACCEPT_NEW_DATA=1 is set."""
    expected = manifest.get(name, {}).get("sha256")
    if path.exists() and expected and iima.sha256_file(path) == expected:
        print(f"{name}: present and verified")
        return
    fetch(path)  # raises if the service cannot be reached: no silent fallback
    if expected and os.environ.get("VMM_ACCEPT_NEW_DATA") != "1":
        iima.check_sha256(path, expected)
    manifest[name] = {**meta, "downloaded": dt.date.today().isoformat(), "sha256": iima.sha256_file(path)}
    print(f"{name}: downloaded and recorded")


def main() -> None:
    MARKET.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    ensure("india_vix", MARKET / "india_vix.csv", lambda p: fetch_vix(), manifest,
           {"source": "NSE India VIX, retrieved from Yahoo Finance (^INDIAVIX)"})
    from vmm.data.market import fetch_tri

    for fname, (index_name, y0, y1) in TRI.items():
        def get(p: Path, index_name=index_name, y0=y0, y1=y1) -> None:
            s = fetch_tri(index_name, y0, y1)
            s.rename("Total Returns Index").rename_axis("Date").reset_index().to_csv(p, index=False,
                                                                                    date_format="%Y-%m-%d")
        ensure(fname.removesuffix(".csv"), MARKET / fname, get, manifest,
               {"source": f"niftyindices.com total returns index, {index_name}, {y0}-{y1} (one request per year)"})
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
