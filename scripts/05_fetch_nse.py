"""Download NSE daily bhavcopies (equity derivatives, cash market) and the derivatives ban list, 2003-2025.

Files are stored as served under data/raw/nse/<kind>/<year>/ and are not redistributed. Each zip is checked
against the date it was requested for; a 404 means the exchange was closed. Progress is recorded in
data/raw/nse/fetch_log.jsonl (date, kind, status, bytes, sha256), so the run can be stopped and resumed.
Reference files go to data/raw/nse/ref/ first: NSE's symbol-change list and its corporate-action records (from the
exchange's corporate-filings API, one window per year), with the fetch date and sha256 in ref/manifest.json.
Usage: python scripts/05_fetch_nse.py [start YYYY-MM-DD] [end YYYY-MM-DD] [--reference-only]
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

from vmm.config import load_config
from vmm.data import iima, nse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "nse"
LOG = OUT / "fetch_log.jsonl"
KINDS = {"fo": nse.fo_url, "cm": nse.cm_url, "ban": nse.secban_url}
PAUSE = 0.12  # seconds between requests
REF = OUT / "ref"
SYMBOL_CHANGES = "https://nsearchives.nseindia.com/content/equities/symbolchange.csv"
CA_HOME = "https://www.nseindia.com/"
CA_PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-actions"
CA_API = "https://www.nseindia.com/api/corporates-corporateActions"
CA_WINDOWS = ([("01-01-2003", "31-12-2005"), ("01-01-2006", "31-12-2009")]
              + [(f"01-01-{y}", f"31-12-{y}") for y in range(2010, 2026)])
BROWSER = {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
           "Accept-Language": "en-US,en;q=0.9", "Upgrade-Insecure-Requests": "1", "Sec-Fetch-Dest": "document",
           "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Site": "none", "Sec-Fetch-User": "?1"}


def fetch_reference() -> None:
    """Symbol changes and corporate-action records; files already present are kept."""
    REF.mkdir(parents=True, exist_ok=True)
    man_path = REF / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}

    def keep(name: str, blob: bytes, url: str) -> None:
        (REF / name).write_bytes(blob)
        manifest[name] = {"url": url, "fetched": dt.date.today().isoformat(), "bytes": len(blob),
                          "sha256": hashlib.sha256(blob).hexdigest()}
        man_path.write_text(json.dumps(manifest, indent=2) + "\n")

    s = requests.Session()
    s.headers.update({**nse.HEADERS, **BROWSER})
    if not (REF / "symbolchange.csv").exists():
        r = fetch(s, SYMBOL_CHANGES)
        if r is None or r.status_code != 200:
            raise RuntimeError(f"symbol-change file not available ({getattr(r, 'status_code', 'none')})")
        keep("symbolchange.csv", r.content, SYMBOL_CHANGES)
    todo = [(a, b) for a, b in CA_WINDOWS if not (REF / f"corporate_actions_{a[-4:]}_{b[-4:]}.json").exists()]
    if todo:
        s.get(CA_HOME, timeout=20)
        s.get(CA_PAGE, timeout=20, headers={"Referer": CA_HOME})
    for a, b in todo:
        r = s.get(CA_API, params={"index": "equities", "from_date": a, "to_date": b}, timeout=180,
                  headers={"Referer": CA_PAGE, "Accept": "*/*", "X-Requested-With": "XMLHttpRequest"})
        body = r.text.lstrip()
        if r.status_code != 200 or not body.startswith("["):
            raise RuntimeError(f"corporate actions {a} to {b}: status {r.status_code}, body {body[:60]!r}")
        keep(f"corporate_actions_{a[-4:]}_{b[-4:]}.json", body.encode(), r.url)
        print(f"corporate actions {a} to {b}: {len(json.loads(body))} rows", flush=True)
        time.sleep(2)


def done_keys() -> set[tuple[str, str]]:
    if not LOG.exists():
        return set()
    keys = set()
    for line in LOG.read_text().splitlines():
        r = json.loads(line)
        if r["status"] in ("ok", "closed", "missing"):  # a 404 from the archive is final
            keys.add((r["date"], r["kind"]))
    return keys


def fetch(session: requests.Session, url: str) -> requests.Response | None:
    for attempt in range(4):
        try:
            r = session.get(url, timeout=30)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code in (200, 404):
            return r
        time.sleep(2 * (attempt + 1))
    return r


def weekend_sessions(cfg: dict) -> list[dt.date]:
    """Weekend trading sessions, taken from the IIMA daily calendar."""
    d = ROOT / cfg["data"]["raw_dir"] / "iima" / cfg["data"]["release"]
    f = iima.load_factors(d / f"{cfg['data']['release']}_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv")
    return [t.date() for t in f.index if t.weekday() >= 5]


def main(start: dt.date, end: dt.date) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    days = nse.candidate_days(start, end, extra=weekend_sessions(cfg))
    done = done_keys()
    session = requests.Session()
    session.headers.update(nse.HEADERS)
    OUT.mkdir(parents=True, exist_ok=True)
    n_ok = n_closed = n_fail = 0
    with LOG.open("a") as log:
        for i, d in enumerate(days):
            for kind, url_of in KINDS.items():
                if (d.isoformat(), kind) in done:
                    continue
                url = url_of(d)
                r = fetch(session, url)
                rec = {"date": d.isoformat(), "kind": kind, "url": url}
                if r is None or r.status_code not in (200, 404):
                    rec["status"] = f"error {getattr(r, 'status_code', 'none')}"
                    n_fail += 1
                elif r.status_code == 404:
                    rec["status"] = "closed" if kind != "ban" else "missing"
                    n_closed += kind != "ban"
                else:
                    blob = r.content
                    try:
                        if kind != "ban":
                            nse.check_date(blob, d)
                        path = OUT / kind / f"{d:%Y}" / url.rsplit("/", 1)[1]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(blob)
                        rec.update(status="ok", bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
                        n_ok += 1
                    except Exception as e:  # wrong date or unreadable file: record and move on
                        rec["status"] = f"rejected: {e}"[:200]
                        n_fail += 1
                log.write(json.dumps(rec) + "\n")
                log.flush()
                time.sleep(PAUSE)
            if i % 100 == 0:
                print(f"{d}  ok={n_ok} closed={n_closed} failed={n_fail}", flush=True)
    print(f"finished: ok={n_ok} closed={n_closed} failed={n_fail}")


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    fetch_reference()
    if "--reference-only" not in sys.argv:
        a = dt.date.fromisoformat(args[0]) if len(args) > 0 else dt.date(2003, 1, 1)
        b = dt.date.fromisoformat(args[1]) if len(args) > 1 else dt.date(2025, 12, 31)
        main(a, b)
