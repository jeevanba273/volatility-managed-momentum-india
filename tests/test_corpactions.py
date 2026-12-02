"""Corporate-action purpose parsing (real NSE purpose strings) and the combined action table."""
import json
import zipfile

import pandas as pd
import pytest

from vmm.data import corpactions as CA


@pytest.mark.parametrize("purpose,kind,ratio", [
    ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share", "split", 0.1),
    ("Fv Split Rs.10 To Rs.2", "split", 0.2),
    ("Face Value Split From Rs 5 To Re 1", "split", 0.2),
    ("Bonus 1:1 / Face Value Split From 10/- To Face Value 2/-", "bonus+split", 0.1),
    ("Bonus 1:1", "bonus", 0.5),
    ("Bonus 2:5", "bonus", 5 / 7),
    ("Bonus 3:2", "bonus", 2 / 5),
    ("Consolidation Of Equity Shares From Re 1 Per Share To Rs 10 Per Share", "consolidation", 10.0),
    ("Fv Spl-Rs10ToRe1", "split", 0.1),
    ("Fv Spl Rs.5ToRs.2", "split", 0.4),
    ("Fv Split Rs.10/- To Rs.5/", "split", 0.5),
])
def test_price_affecting_ratios(purpose, kind, ratio):
    got_kind, got_ratio, _ = CA.parse_purpose(purpose)
    assert got_kind == kind and got_ratio == pytest.approx(ratio, rel=1e-6)


@pytest.mark.parametrize("purpose", ["Sch Of Agmt- Bonus Deb1:1", "Bonus Preference Shares 21:1", "Bonus Ncrps 1:116"])
def test_non_equity_bonus_never_adjusts(purpose):
    assert CA.parse_purpose(purpose)[:2] == ("bonus_nonequity", 1.0)


@pytest.mark.parametrize("purpose", ["Spl Div-Rs.80/- Per Share", "Div-Fin Rs.5+Spl Rs.10   Purpose Revised",
                                     "Annual General Meeting/Dividend - Rs 2.50 Per Share", "Buy Back", ""])
def test_non_price_actions_are_neutral(purpose):
    assert CA.parse_purpose(purpose)[:2] == ("none", 1.0)


@pytest.mark.parametrize("purpose", ["Split 1:5", "Stock Split",
                                     "Sub-Division Of 1 Equity Share Of Rs.10/- Into 10 Equity Shares Of Re.1/-"])
def test_ambiguous_wording_blocks(purpose):
    kind, ratio, note = CA.parse_purpose(purpose)
    assert kind == "unparseable" and ratio is None and note


def test_load_actions_combines_both_sources(tmp_path):
    js = tmp_path / "old.json"
    js.write_text(json.dumps([{"symbol": "CIPLA", "series": "EQ", "subject": "Bonus 3:2", "exDate": "24-Apr-2006"},
                              {"symbol": "ACC", "series": "EQ", "subject": "Dividend Rs.5", "exDate": "02-Jun-2006"}]))
    z = tmp_path / "new.csv.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("ca.csv", "symbol,company,series,isin,purpose,ex_date,record_date,face_value,kind,ratio,note\n"
                             "LITL,Lanco,EQ,INE1,Fv Split Rs.10 To Re.1,04-Jan-2010,-,1.0,split,0.1,\n")
    a = CA.load_actions(js, z)
    f = CA.price_factors(a)
    assert f.loc[("CIPLA", pd.Timestamp("2006-04-24"))] == pytest.approx(0.4)
    assert f.loc[("LITL", pd.Timestamp("2010-01-04"))] == pytest.approx(0.1)
    assert ("ACC", pd.Timestamp("2006-06-02")) not in f.index  # dividends do not move the price factor


@pytest.mark.parametrize("purpose,kind,ratio", [
    ("Intdiv-Rs 3persh/Bonus1:1", "bonus", 0.5),            # TCS, July 2006
    ("Agm/Div-Rs.2/Fv Rs10tors5", "split", 0.5),            # Bharti Airtel, July 2009
    ("Agm/Div-20%/Fv Rs10tors2 Purpose Revised", "split", 0.2),
])
def test_compact_wording_of_the_older_records(purpose, kind, ratio):
    k, r, _ = CA.parse_purpose(purpose)
    assert k == kind and r == pytest.approx(ratio)


def test_differential_voting_rights_are_not_a_face_value_change():
    assert CA.parse_purpose("Rights Eq 1:6/Dif Vot 1:6")[0] == "rights"  # a rights issue, not a split


@pytest.mark.parametrize("purpose", ["Rights 1:1 @ Premium Rs 48/-", "Rights 19:67 @ Premium Rs 215 Per Share",
                                     "Agm/Dividend/Rights 1:5"])
def test_rights_issues_are_flagged_without_a_ratio(purpose):
    assert CA.parse_purpose(purpose)[:2] == ("rights", 1.0)


def test_load_actions_reads_several_json_windows(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps([{"symbol": "CIPLA", "series": "EQ", "subject": "Bonus 3:2", "exDate": "24-Apr-2006"}]))
    b.write_text(json.dumps([{"symbol": "LITL", "series": "EQ", "subject": "Fv Split Rs.10 To Re.1",
                              "exDate": "04-Jan-2010"}]))
    f = CA.price_factors(CA.load_actions([a, b], None))
    assert f.loc[("CIPLA", pd.Timestamp("2006-04-24"))] == pytest.approx(0.4)
    assert f.loc[("LITL", pd.Timestamp("2010-01-04"))] == pytest.approx(0.1)



@pytest.mark.parametrize("purpose", ["Scheme Of Arrangement", " Demerger", "Composite Scheme Of Arrangement",
                                     "Sch Of Arngmnt-Demerger  Rd Revised", "Scheme Of Demerger"])
def test_demergers_are_flagged_without_a_ratio(purpose):
    assert CA.parse_purpose(purpose)[:2] == ("arrangement", 1.0)


def test_amalgamation_alone_does_not_move_the_price():
    assert CA.parse_purpose("Scheme Of Amalgamation")[0] == "none"


def test_zero_return_dates_are_demergers_and_rights_issues():
    a = pd.DataFrame({"symbol": ["TRIVENI", "ACC", "M&MFIN"], "series": "EQ",
                      "ex_date": pd.to_datetime(["2011-05-03", "2011-06-01", "2020-07-22"]), "purpose": "",
                      "kind": ["arrangement", "none", "rights"], "ratio": [1.0, 1.0, 1.0]})
    assert list(CA.zero_return_dates(a)) == [("M&MFIN", pd.Timestamp("2020-07-22")),
                                             ("TRIVENI", pd.Timestamp("2011-05-03"))]
