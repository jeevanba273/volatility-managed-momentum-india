"""IIM Ahmedabad Indian Fama-French and momentum data library (Agarwalla, Jacob and Varma).

Files are daily, monthly or yearly CSVs with returns in per cent. Loaders return decimals.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/"
FACTOR_COLUMNS = ["SMB", "HML", "WML", "MF", "RF"]
LEG_COLUMNS = ["WB", "WS", "LB", "LS"]
_LEG_ALIASES = {
    "Portfolio WB returns (%)": "WB", "Portfolio WS returns (%)": "WS",
    "Portfolio LB returns (%)": "LB", "Portfolio LS returns (%)": "LS",
    "WB": "WB", "WS": "WS", "LB": "LB", "LS": "LS",
}


def _http_get(url: str) -> bytes:
    r = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.content


def download_release(release: str, out_dir: Path, kinds: tuple[str, ...]) -> dict[str, Path]:
    """Download {release}_{kind}.csv for each kind into out_dir; return kind -> path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind in kinds:
        name = f"{release}_{kind}.csv"
        p = out_dir / name
        p.write_bytes(_http_get(f"{BASE_URL}DATA/{name}"))
        paths[kind] = p
    return paths


def archive_url(release: str) -> str:
    """URL of the zip that holds every file of one release."""
    return f"{BASE_URL}archive/{release}.zip"


def extract_release_zip(zip_path: Path, out_dir: Path) -> list[Path]:
    """Extract a release zip (flat CSV files only); refuse any member that would escape out_dir."""
    import zipfile

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        for m in members:
            target = (out_dir / m).resolve()
            if root not in target.parents:
                raise ValueError(f"unsafe path in zip: {m}")
        paths = []
        for m in members:
            target = out_dir / m
            target.write_bytes(zf.read(m))
            paths.append(target)
    return sorted(paths)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sha256(path: Path, expected: str | None) -> None:
    """Raise if the file's SHA-256 differs from the recorded checksum (no check when none is recorded)."""
    if expected is None:
        return
    got = sha256_file(path)
    if got != expected:
        raise ValueError(f"checksum mismatch for {path.name}: expected {expected}, got {got}. The library may have "
                         "replaced this release; results would no longer match the paper.")


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["NA", ""])
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date").sort_index()


def load_factors(path: Path) -> pd.DataFrame:
    """Daily (or monthly) factor returns in decimals; rows with any missing value dropped."""
    df = _read(path)
    missing = [c for c in FACTOR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"factor file {path} lacks columns {missing}")
    return (df[FACTOR_COLUMNS] / 100.0).dropna(how="any")


def load_legs(path: Path) -> pd.DataFrame:
    """Size-momentum portfolio returns (big/small winners and losers) in decimals."""
    df = _read(path)
    unknown = [c for c in df.columns if c not in _LEG_ALIASES]
    if unknown:
        raise ValueError(f"unknown leg columns in {path}: {unknown}")
    df = df.rename(columns=_LEG_ALIASES)
    return (df[LEG_COLUMNS] / 100.0).dropna(how="all")  # a portfolio missing on a day leaves the others intact


def to_monthly(daily: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Compound daily simple returns within each calendar month, indexed by month-end."""
    return (1.0 + daily).resample("ME").prod(min_count=1) - 1.0


def verify_release(factors: pd.DataFrame, legs: pd.DataFrame) -> dict:
    """Consistency checks for one release: coverage, missing values, WML rebuilt from its legs."""
    legs = legs.dropna(how="any")  # the rebuild needs all four portfolios on a day
    common = factors.index.intersection(legs.index)
    rebuilt = 0.5 * ((legs.WS - legs.LS) + (legs.WB - legs.LB))
    corr = float(np.corrcoef(rebuilt.loc[common], factors.WML.loc[common])[0, 1])
    ann = lambda s: float(s.mean() * 252)  # noqa: E731
    notes = [
        f"annualised mean MF = {ann(factors.MF):.4f}, RF = {ann(factors.RF):.4f}, MF+RF = {ann(factors.MF + factors.RF):.4f}",
        "MF definition (excess or total market return) must be confirmed from the IIMA FAQ or working paper",
    ]
    return {
        "first_date": str(factors.index.min().date()),
        "last_date": str(factors.index.max().date()),
        "n_days": int(len(factors)),
        "n_missing": int(factors.isna().sum().sum()),
        "n_common_with_legs": int(len(common)),
        "wml_rebuild_corr": corr,
        "wml_rebuild_mean_abs_diff": float((rebuilt.loc[common] - factors.WML.loc[common]).abs().mean()),
        "mf_is_excess": None,
        "notes": notes,
    }
