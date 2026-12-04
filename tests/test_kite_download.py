import datetime as dt

from vmm.data import kite_download as KD


def test_date_chunks_cover_the_range_without_overlap_and_within_the_limit():
    ch = KD.date_chunks(dt.date(2026, 1, 1), dt.date(2026, 4, 30), days=55)
    assert ch[0][0] == dt.date(2026, 1, 1) and ch[-1][1] == dt.date(2026, 4, 30)
    assert all((b - a).days < 55 for a, b in ch)
    assert all(ch[i][1] + dt.timedelta(days=1) == ch[i + 1][0] for i in range(len(ch) - 1))


def test_stock_futures_exclude_index_futures():
    ins = [{"name": "RELIANCE", "instrument_type": "FUT", "segment": "NFO-FUT"},
           {"name": "NIFTY", "instrument_type": "FUT", "segment": "NFO-FUT"},
           {"name": "RELIANCE", "instrument_type": "CE", "segment": "NFO-OPT"}]
    assert [i["name"] for i in KD.stock_futures(ins)] == ["RELIANCE"]
