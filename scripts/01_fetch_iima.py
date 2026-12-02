"""Download the pinned IIMA releases (primary and drift-check) as zips, extract them, and write the manifest.

The files are not redistributed; data/manifest.json records URLs and SHA-256 checksums so that anyone can
download the same release and verify it.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from vmm.config import load_config
from vmm.data import iima

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    raw = ROOT / cfg["data"]["raw_dir"] / "iima"
    manifest_path = ROOT / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for release in (cfg["data"]["release"], cfg["data"]["drift_release"]):
        url = iima.archive_url(release)
        zpath = raw / "zips" / f"{release}.zip"
        zpath.parent.mkdir(parents=True, exist_ok=True)
        zpath.write_bytes(iima._http_get(url))
        iima.check_sha256(zpath, manifest.get(f"iima_{release}", {}).get("zip_sha256"))  # stop if the release changed
        files = iima.extract_release_zip(zpath, raw / release)
        manifest[f"iima_{release}"] = {
            "source": "IIM Ahmedabad Indian Fama-French and momentum data library (Agarwalla, Jacob and Varma)",
            "url": url,
            "zip_sha256": iima.sha256_file(zpath),
            "zip_bytes": zpath.stat().st_size,
            "downloaded": dt.date.today().isoformat(),
            "files": {p.name: iima.sha256_file(p) for p in files},
        }
        print(f"{release}: {len(files)} files")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
