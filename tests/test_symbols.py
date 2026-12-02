"""Historical NSE symbols mapped to the symbol a company trades under today."""
import pandas as pd

from vmm.data import symbols as S

CH = pd.DataFrame({"old": ["INFOSYSTCH", "A", "B", "X"], "new": ["INFY", "B", "C", "Y"],
                   "date": pd.to_datetime(["2011-06-29", "2010-01-04", "2015-01-05", "2012-01-02"])})


def _map(syms, dates):
    return list(S.canonical(pd.Series(syms), pd.Series(pd.to_datetime(dates)), CH))


def test_an_old_symbol_maps_to_the_current_one():
    assert _map(["INFOSYSTCH", "INFY", "ACC"], ["2006-07-13", "2012-01-02", "2006-07-13"]) == ["INFY", "INFY", "ACC"]


def test_chains_of_changes_are_followed():
    assert _map(["A", "B", "C"], ["2009-01-01", "2012-01-02", "2016-01-01"]) == ["C", "C", "C"]


def test_a_symbol_reused_after_the_change_belongs_to_another_company():
    assert _map(["X", "X"], ["2011-12-30", "2013-05-01"]) == ["Y", "X"]


def test_load_changes_strips_and_parses(tmp_path):
    p = tmp_path / "symbolchange.csv"
    p.write_text("NAME OF THE COMPANY,OLD SYMBOL,NEW SYMBOL,EFFECTIVE DATE\n Infosys Limited,INFOSYSTCH ,INFY,29-JUN-2011\n")
    ch = S.load_changes(p)
    assert ch.iloc[0].to_dict() == {"old": "INFOSYSTCH", "new": "INFY", "date": pd.Timestamp("2011-06-29")}
