import pandas as pd

from vmm.data import breeze_plan as BP


def _futures():
    rows = []
    for d in pd.to_datetime(["2016-03-31", "2016-04-27", "2016-04-29"]):
        for s in ("A", "B", "C"):
            for e in pd.to_datetime(["2016-04-28", "2016-05-26", "2016-06-30"]):
                if e > d:
                    rows.append({"date": d, "symbol": s, "expiry": e})
    return pd.DataFrame(rows)


def test_month_end_requests_sample_the_new_book_and_use_its_near_contract():
    w = pd.DataFrame({"A": [0.5, 0.5], "B": [-0.5, 0.0], "C": [0.0, -0.5]},
                     index=pd.to_datetime(["2016-03-31", "2016-04-30"]))
    plan = BP.month_end_requests(w, _futures(), per_day=5, seed=0, start="2016-03", end="2016-04")
    first = plan[plan["date"] == "2016-03-31"]
    # formation day 31 March: the April book is A and C, bought in the near (April) contract
    assert sorted(first["symbol"]) == ["A", "C"] and set(first["expiry"]) == {pd.Timestamp("2016-04-28")}
    assert (plan["kind"] == "month_end").all()


def test_month_end_requests_sample_at_most_per_day_and_repeat_with_the_seed():
    w = pd.DataFrame({s: [1.0, 1.0] for s in "ABC"}, index=pd.to_datetime(["2016-03-31", "2016-04-30"]))
    a = BP.month_end_requests(w, _futures(), per_day=2, seed=3, start="2016-03", end="2016-04")
    b = BP.month_end_requests(w, _futures(), per_day=2, seed=3, start="2016-03", end="2016-04")
    assert a.groupby("date").size().max() == 2 and a.equals(b)


def test_roll_requests_take_the_near_and_next_contract_the_day_before_expiry():
    w = pd.DataFrame({"A": [0.5, 0.5]}, index=pd.to_datetime(["2016-03-31", "2016-04-30"]))
    plan = BP.roll_requests(w, _futures(), per_day=5, seed=0, start="2016-04", end="2016-04")
    assert set(plan["date"]) == {pd.Timestamp("2016-04-27")}
    assert sorted(plan["expiry"]) == [pd.Timestamp("2016-04-28"), pd.Timestamp("2016-05-26")]
    assert set(plan["kind"]) == {"roll_near", "roll_next"}


def test_breeze_rows_become_traded_minute_bars_in_time_order():
    rows = pd.DataFrame({"datetime": ["2012-10-31 15:01:00", "2012-10-31 15:00:00", "2012-10-31 15:02:00"],
                         "open": [1.0, 2.0, 3.0], "high": [1.5, 2.5, 3.5], "low": [0.5, 1.5, 2.5],
                         "close": [1.2, 2.2, 3.2], "volume": [10, 20, 0], "open_interest": [5, 5, 5],
                         "stock_code": "X", "symbol": "X"})
    b = BP.to_bars(rows)
    assert list(b.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert b["date"].tolist() == list(pd.to_datetime(["2012-10-31 15:00", "2012-10-31 15:01"]))
    assert b["close"].tolist() == [2.2, 1.2]


def test_an_empty_breeze_response_gives_empty_bars():
    b = BP.to_bars(pd.DataFrame())
    assert b.empty and list(b.columns) == ["date", "open", "high", "low", "close", "volume"]


def test_a_failed_breeze_call_is_not_mistaken_for_a_day_without_trades():
    assert BP.response_rows({"Success": None, "Status": 500, "Error": "Rate limit exceeded"}) is None
    assert BP.response_rows(None) is None
    assert BP.response_rows({"Status": 401, "Error": "Session expired"}) is None
    empty = BP.response_rows({"Success": [], "Status": 200, "Error": None})
    assert empty is not None and empty.empty
    rows = BP.response_rows({"Success": [{"datetime": "2012-10-31 15:00:00", "close": 1.0}], "Status": 200,
                             "Error": None})
    assert len(rows) == 1 and rows["close"].iloc[0] == 1.0


def test_saved_empty_responses_are_retried_once(tmp_path):
    empty, retried, full = tmp_path / "a.parquet", tmp_path / "b.parquet", tmp_path / "c.parquet"
    pd.DataFrame({"symbol": [], "kind": []}).to_parquet(empty)
    pd.DataFrame({"symbol": [], "kind": [], "retried": []}).to_parquet(retried)
    pd.DataFrame({"close": [1.0], "symbol": ["X"], "kind": ["month_end"]}).to_parquet(full)
    assert BP.needs_retry(empty) and not BP.needs_retry(retried) and not BP.needs_retry(full)
    assert not BP.needs_retry(tmp_path / "missing.parquet")
