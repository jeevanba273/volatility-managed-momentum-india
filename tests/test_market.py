from pathlib import Path

import pandas as pd
import pytest

from vmm.data import market

FIX = Path(__file__).parent / "fixtures"


def test_load_index_tri_parses_dates_and_sorts():
    s = market.load_index_tri(FIX / "nifty_tri_small.csv")
    assert isinstance(s.index, pd.DatetimeIndex) and s.index.is_monotonic_increasing
    assert s.index[0] == pd.Timestamp("2020-01-01")
    assert s.iloc[0] == pytest.approx(100.0)


def test_load_index_tri_accepts_api_json_rows(tmp_path):
    rows = [{"Date": "02 Jan 2020", "TotalReturnsIndex": "110.0"}, {"Date": "01 Jan 2020", "TotalReturnsIndex": "100.0"}]
    s = market.index_tri_from_rows(rows)
    assert list(s.to_numpy()) == [100.0, 110.0]


def test_tri_year_windows():
    w = market.tri_year_windows(2019, 2021)
    assert w == [("01-Jan-2019", "31-Dec-2019"), ("01-Jan-2020", "31-Dec-2020"), ("01-Jan-2021", "31-Dec-2021")]


def test_fetch_tri_stitches_years():
    calls = []

    def fake_post(cinfo: str) -> list[dict]:
        calls.append(cinfo)
        year = cinfo.split("startDate':'01-Jan-")[1][:4]
        return [{"Date": f"31 Dec {year}", "TotalReturnsIndex": f"{int(year) - 2000}.0"},
                {"Date": f"02 Jan {year}", "TotalReturnsIndex": "1.0"}]

    s = market.fetch_tri("NIFTY 50", 2019, 2020, post=fake_post)
    assert len(calls) == 2 and "'name':'NIFTY 50'" in calls[0] and "'indexName':'NIFTY 50'" in calls[0]
    assert list(s.index) == [pd.Timestamp("2019-01-02"), pd.Timestamp("2019-12-31"),
                             pd.Timestamp("2020-01-02"), pd.Timestamp("2020-12-31")]
    assert s.loc["2020-12-31"] == 20.0


def test_index_returns():
    s = pd.Series([100.0, 110.0], index=pd.to_datetime(["2020-01-01", "2020-01-02"]))
    r = market.index_returns(s)
    assert len(r) == 1 and r.iloc[0] == pytest.approx(0.10)


def test_load_india_vix_reads_close_with_padded_headers():
    v = market.load_india_vix(FIX / "vix_small.csv")
    assert v.index[0] == pd.Timestamp("2009-03-02")
    assert v.loc["2009-03-03"] == pytest.approx(45.5)


def test_load_india_vix_iso_dates_not_day_first(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("Date,Open,High,Low,Close\n2008-03-04,30,31,29,30.5\n2008-03-03,29,30,28,29.5\n")
    v = market.load_india_vix(p)
    assert list(v.index) == [pd.Timestamp("2008-03-03"), pd.Timestamp("2008-03-04")]


def test_load_india_vix_rejects_non_positive(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("Date ,Open ,High ,Low ,Close \n02-MAR-2009,40,41,39,0\n")
    with pytest.raises(ValueError):
        market.load_india_vix(p)
