from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vmm.config import load_config
from vmm.data import iima

FIX = Path(__file__).parent / "fixtures"


def test_load_config_reads_pinned_release():
    cfg = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
    assert cfg["data"]["release"] == "2025-12"
    assert cfg["strategy"]["target_ann"] == 0.12
    assert cfg["strategy"]["cap"] == 2.0


def test_load_factors_units_and_columns():
    f = iima.load_factors(FIX / "iima_daily_small.csv")
    assert list(f.columns) == ["SMB", "HML", "WML", "MF", "RF"]
    assert pd.Timestamp("1993-10-01") not in f.index  # NA row dropped
    assert f.loc["1993-10-04", "SMB"] == pytest.approx(0.0138655770107465, rel=1e-12)
    assert isinstance(f.index, pd.DatetimeIndex) and f.index.is_monotonic_increasing


def test_load_legs_header_variants(tmp_path):
    legs = iima.load_legs(FIX / "iima_legs_small.csv")
    assert list(legs.columns) == ["WB", "WS", "LB", "LS"]
    assert legs.loc["1993-10-05", "WB"] == pytest.approx(0.01)
    alt = tmp_path / "alt.csv"
    alt.write_text("Date,WB,WS,LB,LS\n1993-10-04,1,2,3,4\n")
    assert list(iima.load_legs(alt).columns) == ["WB", "WS", "LB", "LS"]
    bad = tmp_path / "bad.csv"
    bad.write_text("Date,Winners Big,WS,LB,LS\n1993-10-04,1,2,3,4\n")
    with pytest.raises(ValueError):
        iima.load_legs(bad)


def test_to_monthly_compounds():
    s = pd.Series([0.01, 0.02], index=pd.to_datetime(["2020-01-02", "2020-01-03"]))
    m = iima.to_monthly(s)
    assert len(m) == 1
    assert m.iloc[0] == pytest.approx(0.0302)
    assert m.index[0] == pd.Timestamp("2020-01-31")


def test_to_monthly_frame_keeps_columns():
    df = pd.DataFrame({"a": [0.01, 0.02], "b": [0.0, 0.1]}, index=pd.to_datetime(["2020-01-02", "2020-02-03"]))
    m = iima.to_monthly(df)
    assert list(m.columns) == ["a", "b"] and len(m) == 2


def _consistent_frames():
    idx = pd.bdate_range("2020-01-01", periods=60)
    rng = np.random.default_rng(0)
    legs = pd.DataFrame(rng.normal(0, 0.01, (60, 4)), index=idx, columns=["WB", "WS", "LB", "LS"])
    wml = 0.5 * ((legs.WS - legs.LS) + (legs.WB - legs.LB))
    f = pd.DataFrame({"SMB": 0.0, "HML": 0.0, "WML": wml, "MF": rng.normal(0.0003, 0.01, 60), "RF": 0.0002}, index=idx)
    return f, legs


def test_verify_release_rebuild():
    f, legs = _consistent_frames()
    rep = iima.verify_release(f, legs)
    assert rep["wml_rebuild_corr"] == pytest.approx(1.0)
    assert rep["n_days"] == 60 and rep["n_missing"] == 0
    assert rep["mf_is_excess"] is None
    assert any("MF" in n for n in rep["notes"])


def test_download_release_writes_files(tmp_path, monkeypatch):
    calls = []

    def fake_get(url):
        calls.append(url)
        return b"Date,SMB\n"

    monkeypatch.setattr(iima, "_http_get", fake_get)
    out = iima.download_release("2025-12", tmp_path, ("FourFactors_and_Market_Returns_Daily",))
    p = out["FourFactors_and_Market_Returns_Daily"]
    assert p.exists() and p.read_bytes() == b"Date,SMB\n"
    assert calls == ["https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/DATA/2025-12_FourFactors_and_Market_Returns_Daily.csv"]


def test_archive_url():
    assert iima.archive_url("2025-09") == "https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/archive/2025-09.zip"


def test_extract_release_zip(tmp_path):
    import zipfile
    z = tmp_path / "2025-09.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("2025-09_FourFactors_and_Market_Returns_Daily.csv", "Date,SMB\n")
        zf.writestr("../evil.csv", "x")  # path traversal must be refused
    with pytest.raises(ValueError):
        iima.extract_release_zip(z, tmp_path / "out")
    z2 = tmp_path / "ok.zip"
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr("2025-09_FourFactors_and_Market_Returns_Daily.csv", "Date,SMB\n")
    files = iima.extract_release_zip(z2, tmp_path / "out")
    assert [p.name for p in files] == ["2025-09_FourFactors_and_Market_Returns_Daily.csv"]
    assert files[0].read_text() == "Date,SMB\n"


def test_sha256_file(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes(b"abc")
    assert iima.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_check_sha256_against_manifest(tmp_path):
    from vmm.data import iima as I
    f = tmp_path / "release.zip"
    f.write_bytes(b"pinned release")
    I.check_sha256(f, I.sha256_file(f))  # matching checksum passes
    I.check_sha256(f, None)  # nothing recorded yet: nothing to compare
    import pytest
    with pytest.raises(ValueError, match="checksum"):
        I.check_sha256(f, "0" * 64)


def test_load_legs_keeps_other_legs_when_one_is_missing(tmp_path):
    from vmm.data import iima as I
    src = (Path(__file__).parent / "fixtures" / "iima_legs_small.csv").read_text().splitlines()
    header, rows = src[0], src[1:]
    cols = header.split(",")
    lb = next(i for i, c in enumerate(cols) if "LB" in c)
    parts = rows[-1].split(",")
    parts[lb] = "NA"  # only the big-loser portfolio is missing that day
    rows[-1] = ",".join(parts)
    p = tmp_path / "legs.csv"
    p.write_text("\n".join([header, *rows]) + "\n")
    legs = I.load_legs(p)
    day = legs.index[legs.LB.isna()]
    assert len(day) == 1 and legs.loc[day[0], ["WB", "WS", "LS"]].notna().all()
