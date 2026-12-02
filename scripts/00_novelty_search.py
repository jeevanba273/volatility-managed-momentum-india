"""Search OpenAlex for prior work. Needs OPENALEX_API_KEY in the environment; output: results/novelty_openalex.json."""
from __future__ import annotations

import os
from pathlib import Path

from vmm import novelty

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    key = os.environ.get("OPENALEX_API_KEY", "")
    if not key:
        raise SystemExit("set OPENALEX_API_KEY to run the search")
    works = novelty.run_openalex(novelty.build_queries(), key=key)
    novelty.save_works(works, ROOT / "results" / "novelty_openalex.json")
    print(f"{len(works)} unique works saved")
