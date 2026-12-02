import datetime as dt
import io
import zipfile

import pandas as pd
import pytest

from vmm.data import nse


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, text)
    return buf.getvalue()


def test_urls_switch_format_at_the_2024_cutover():
    d1, d2 = dt.date(2004, 1, 30), dt.date(2025, 1, 31)
    assert nse.fo_url(d1) == "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/2004/JAN/fo30JAN2004bhav.csv.zip"
    assert nse.cm_url(d1) == "https://nsearchives.nseindia.com/content/historical/EQUITIES/2004/JAN/cm30JAN2004bhav.csv.zip"
    assert nse.fo_url(d2) == "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_20250131_F_0000.csv.zip"
    assert nse.cm_url(d2) == "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20250131_F_0000.csv.zip"
    assert nse.fo_url(dt.date(2024, 7, 5)).endswith("fo05JUL2024bhav.csv.zip")  # last legacy day before 8 Jul 2024
    assert nse.fo_url(dt.date(2024, 7, 8)).endswith("20240708_F_0000.csv.zip")
    assert nse.secban_url(dt.date(2015, 3, 2)) == "https://nsearchives.nseindia.com/archives/fo/sec_ban/fo_secban_02032015.csv"


def test_file_date_reads_both_formats():
    legacy = _zip("fo30JAN2004bhav.csv", "INSTRUMENT,SYMBOL,EXPIRY_DT,TIMESTAMP\nFUTSTK,ACC,26-Feb-2004,30-JAN-2004\n")
    udiff = _zip("BhavCopy.csv", "TradDt,BizDt,FinInstrmTp,TckrSymb\n2025-01-31,2025-01-31,STF,ACC\n")
    assert nse.file_date(legacy) == dt.date(2004, 1, 30)
    assert nse.file_date(udiff) == dt.date(2025, 1, 31)


def test_check_date_rejects_a_file_for_another_day():
    other = _zip("cm29JAN2004bhav.csv", "SYMBOL,SERIES,CLOSE,PREVCLOSE,TIMESTAMP\nACC,EQ,1,1,29-JAN-2004\n")
    with pytest.raises(ValueError, match="date"):
        nse.check_date(other, dt.date(2004, 1, 30))


def test_candidate_days_are_weekdays_plus_known_sessions():
    days = nse.candidate_days(dt.date(2010, 1, 1), dt.date(2010, 1, 10), extra=[dt.date(2010, 1, 9)])
    assert dt.date(2010, 1, 2) not in days  # Saturday without a known session
    assert dt.date(2010, 1, 9) in days  # weekend session taken from another calendar
    assert days == sorted(days) and len(days) == 7


LEG_CM = ("SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,\n"
          "ACC,EQ,101,112,100,110,1,100,5,5000,30-JAN-2004,\nACC,BE,1,1,1,7,1,7,5,50,30-JAN-2004,\n")
UDF_CM = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,"
          "PrvsClsgPric,TtlTrfVal\n2025-01-31,2025-01-31,CM,NSE,STK,1,INE1,ACC,EQ,2010,2110,2005,2100,2000,9000\n")
LEG_FO = ("INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTIONTYPE,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,"
          "CHG_IN_OI,TIMESTAMP,\nFUTSTK,ACC,26-Feb-2004,0,XX,1,112,110,111,111.5,10,1,2000,300,30-JAN-2004,\n"
          "FUTIDX,NIFTY,26-Feb-2004,0,XX,1,1,1,1800,1800,10,1,9,0,30-JAN-2004,\n"
          "OPTSTK,ACC,26-Feb-2004,100,CE,1,1,1,5,5,1,1,1,0,30-JAN-2004,\n")
UDF_FO = ("TradDt,BizDt,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,HghPric,LwPric,ClsPric,SttlmPric,OpnIntrst,"
          "ChngInOpnIntrst,TtlTradgVol,TtlTrfVal\n"
          "2025-01-31,2025-01-31,STF,ACC,2025-02-27,,,2110,2090,2101,2101.5,500,-40,20,40000\n"
          "2025-01-31,2025-01-31,IDF,NIFTY,2025-02-27,,,23100,22900,23000,23000,9,0,9,9\n")


def test_parse_cash_both_formats():
    a = nse.parse_cash(_zip("cm.csv", LEG_CM))
    assert list(a.columns) == ["date", "symbol", "series", "open", "high", "low", "close", "prev_close", "value"]
    assert len(a) == 2 and a.loc[a.series == "EQ", "close"].iloc[0] == 110.0
    assert a.loc[a.series == "EQ", ["open", "high", "low"]].iloc[0].tolist() == [101.0, 112.0, 100.0]
    b = nse.parse_cash(_zip("cm.csv", UDF_CM))
    assert b.iloc[0].to_dict() == {"date": pd.Timestamp("2025-01-31"), "symbol": "ACC", "series": "EQ",
                                   "open": 2010.0, "high": 2110.0, "low": 2005.0, "close": 2100.0,
                                   "prev_close": 2000.0, "value": 9000.0}


def test_parse_stock_futures_both_formats():
    a = nse.parse_futures(_zip("fo.csv", LEG_FO))
    assert list(a.columns) == ["date", "symbol", "expiry", "high", "low", "settle", "close", "open_interest",
                               "chg_oi", "contracts"]
    assert len(a) == 1 and a.iloc[0].expiry == pd.Timestamp("2004-02-26") and a.iloc[0].settle == 111.5
    assert (a.iloc[0].chg_oi, a.iloc[0].high, a.iloc[0].low) == (300.0, 112.0, 110.0)
    b = nse.parse_futures(_zip("fo.csv", UDF_FO))
    assert len(b) == 1 and b.iloc[0].symbol == "ACC" and b.iloc[0].settle == 2101.5 and b.iloc[0].chg_oi == -40.0
    assert (b.iloc[0].high, b.iloc[0].low) == (2110.0, 2090.0)


def test_parse_ban_list():
    d, syms = nse.parse_ban("Sr. No.,Securities in Ban For Trade Date 01-Jan-2008\n1,ADLABSFILM\n2,ARVINDMILL\n")
    assert d == dt.date(2008, 1, 1) and syms == ["ADLABSFILM", "ARVINDMILL"]
    d2, syms2 = nse.parse_ban("Securities in Ban For Trade Date 01-Feb-2008 : Nil\n")
    assert d2 == dt.date(2008, 2, 1) and syms2 == []


def test_parse_ban_list_with_long_month_and_upper_case_nil():
    d, syms = nse.parse_ban("Securities in Ban For Trade Date 31-March-2009  NIL\n")
    assert d == dt.date(2009, 3, 31) and syms == []


HDR = "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,"


def test_legacy_file_with_repeated_header_and_joined_records():
    # fo21APR2003bhav.csv: a second header inside the file and two records on one line
    rec_a = "FUTSTK,ACC,24-Apr-2003,0,XX,1,1,1,150,150.5,10,1,2000,100,21-APR-2003,"
    rec_b = "FUTSTK,SBIN,24-Apr-2003,0,XX,1,1,1,300,300.5,10,1,4000,-50,21-APR-2003,"
    text = "\n".join([HDR, rec_a, HDR, rec_a.rstrip(",") + "," + rec_b, ""])
    blob = _zip("fo21APR2003bhav.csv", text)
    assert nse.file_date(blob) == dt.date(2003, 4, 21)
    f = nse.parse_futures(blob).drop_duplicates()
    assert sorted(f.symbol) == ["ACC", "SBIN"] and f.loc[f.symbol == "SBIN", "chg_oi"].iloc[0] == -50.0


def test_legacy_file_with_two_digit_years_and_a_trailer():
    # fo14MAY2012bhav.csv: dates written 14-May-12 and a closing "*Updated" line
    text = HDR + "\nFUTSTK,ACC,31-May-12,0,XX,1,1,1,1200,1201,10,1,2000,0,14-May-12\n\n*Updated\n"
    blob = _zip("fo14MAY2012bhav.csv", text)
    assert nse.file_date(blob) == dt.date(2012, 5, 14)
    f = nse.parse_futures(blob)
    assert len(f) == 1 and f.iloc[0].expiry == pd.Timestamp("2012-05-31")
