"""Literature search on OpenAlex for prior work on volatility-managed momentum, with emphasis on India.

The API key is read from the environment at run time and is never written to disk.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

API = "https://api.openalex.org/works"


def build_queries() -> list[str]:
    return [
        "volatility-managed momentum",
        "risk-managed momentum India",
        "momentum crash India",
        "momentum crashes emerging markets",
        "constant volatility momentum emerging markets",
        "volatility scaling momentum strategy",
        "momentum has its moments",
        "dynamic momentum strategy Daniel Moskowitz emerging",
        "volatility-managed portfolios India",
        "momentum strategies Indian stock market",
        "time-series momentum India risk management",
        "semi-volatility scaling momentum",
        "momentum volatility targeting transaction costs",
        "India VIX momentum returns",
    ]


def abstract_text(inv: dict | None) -> str:
    """Rebuild an abstract from OpenAlex's inverted index."""
    if not inv:
        return ""
    pos = {p: w for w, ps in inv.items() for p in ps}
    return " ".join(pos[i] for i in sorted(pos))


def _row(w: dict) -> dict:
    src = ((w.get("primary_location") or {}).get("source") or {})
    return {"id": w.get("id"), "doi": w.get("doi"), "title": w.get("title"), "year": w.get("publication_year"),
            "venue": src.get("display_name"), "abstract": abstract_text(w.get("abstract_inverted_index"))}


def run_openalex(queries: list[str], key: str, get=requests.get, per_page: int = 50,
                 from_date: str = "2010-01-01") -> list[dict]:
    """Search each query, keep works from from_date on, de-duplicate by DOI (or OpenAlex id)."""
    seen, out = set(), []
    for q in queries:
        r = get(API, params={"search": q, "filter": f"from_publication_date:{from_date}",
                             "per_page": per_page, "api_key": key}, timeout=60)
        r.raise_for_status()
        for w in r.json().get("results", []):
            row = _row(w)
            k = row["doi"] or row["id"]
            if k not in seen:
                seen.add(k)
                row["query"] = q
                out.append(row)
    return out


def save_works(works: list[dict], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(works, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
