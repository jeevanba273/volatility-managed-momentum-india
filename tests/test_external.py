import numpy as np
import pandas as pd
import pytest

from vmm.data import external as X


def test_monthly_returns_run_from_last_close_to_last_close():
    idx = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-14", "2020-02-28", "2020-04-30"])
    close = pd.DataFrame({"A": [99.0, 100.0, 105.0, 110.0, 121.0]}, index=idx)
    r = X.monthly_returns_from_close(close)
    assert r.loc["2020-02-29", "A"] == pytest.approx(0.10)
    # March has no close, so neither March nor April has a return
    assert np.isnan(r.loc["2020-03-31", "A"]) and np.isnan(r.loc["2020-04-30", "A"])


def test_compare_counts_agreement_on_the_masked_cells_only():
    idx = pd.date_range("2020-01-31", periods=4, freq="ME")
    ours = pd.DataFrame({"A": [0.01, 0.02, -0.30, 0.05], "B": [0.10, 0.00, 0.03, np.nan]}, index=idx)
    theirs = pd.DataFrame({"A": [0.012, 0.02, -0.02, 0.05], "B": [0.10, 0.04, 0.03, 0.01]}, index=idx)
    mask = pd.DataFrame(True, index=idx, columns=["A", "B"])
    mask.loc[idx[1], "B"] = False  # B's February mismatch is outside the mask
    out = X.compare(ours, theirs, mask)
    assert out["n"] == 6  # B's April has no return of ours
    assert out["share_within_1pct"] == pytest.approx(5 / 6)
    assert out["share_within_5pct"] == pytest.approx(5 / 6)
    mm = out["mismatches"]
    assert list(mm["symbol"]) == ["A"] and mm["diff"].iloc[0] == pytest.approx(-0.28)


def test_compare_reports_coverage_of_the_masked_cells():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    ours = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, 0.04]}, index=idx)
    theirs = pd.DataFrame({"A": [0.01, 0.02]}, index=idx)  # B has no external history
    out = X.compare(ours, theirs, pd.DataFrame(True, index=idx, columns=["A", "B"]))
    assert out["n"] == 2 and out["n_masked"] == 4 and out["coverage"] == pytest.approx(0.5)


def test_portfolio_effect_weights_return_differences_and_ignores_missing():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    w = pd.DataFrame({"A": [0.5, 0.5], "B": [-0.5, 0.0]}, index=idx)
    delta = pd.DataFrame({"A": [0.10, np.nan], "B": [0.04, 0.20]}, index=idx)
    e = X.portfolio_effect(w, delta)
    assert e.loc[idx[0]] == pytest.approx(0.5 * 0.10 - 0.5 * 0.04)
    assert e.loc[idx[1]] == pytest.approx(0.0)


def test_held_without_last_price_finds_contracts_that_stop_trading():
    idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
    w = pd.DataFrame({"A": [0.5, 0.5], "B": [-0.5, -0.5], "C": [0.0, 0.0]}, index=idx)
    fut = pd.DataFrame({"date": pd.to_datetime(["2020-01-31", "2020-01-31", "2020-02-28", "2020-02-27", "2020-02-28"]),
                        "symbol": ["A", "B", "A", "B", "C"], "settle": [10.0, 5.0, 11.0, 5.5, 3.0]})
    out = X.held_without_last_price(w, fut)
    # B's last price in February is on the 27th, before the month's last futures day (the 28th); C is not held
    assert list(zip(out["month"], out["symbol"])) == [(pd.Timestamp("2020-02-29"), "B")]
    assert out["weight"].iloc[0] == -0.5


def test_crash_audit_lists_the_largest_contributions_to_a_crash_month_with_both_price_sources():
    m = pd.Timestamp("2009-05-31")
    idx = pd.DatetimeIndex([m])
    w = pd.DataFrame({"A": [0.5], "B": [0.5], "C": [-0.5], "D": [-0.5]}, index=idx)
    fut = pd.DataFrame({"A": [0.02], "B": [-0.01], "C": [0.60], "D": [0.10]}, index=idx)
    ours = pd.DataFrame({"A": [0.03], "B": [-0.01], "C": [0.62], "D": [0.11]}, index=idx)
    theirs = pd.DataFrame({"A": [0.03], "B": [np.nan], "C": [0.61], "D": [0.40]}, index=idx)
    events = {(m, "D"): "record"}
    a = X.crash_audit(w, fut, ours, theirs, events, [m], top=2)
    # the two largest losses: short C (0.5 x 60% = -30 points), then short D (-5 points)
    assert list(a["symbol"]) == ["C", "D"] and list(a["leg"]) == ["losers", "losers"]
    assert a["contribution"].tolist() == pytest.approx([-0.30, -0.05])
    assert a.loc[a.symbol == "D", "yahoo_minus_ours"].iloc[0] == pytest.approx(0.29)
    assert a.loc[a.symbol == "D", "adjustment"].iloc[0] == "record" and a.loc[a.symbol == "C", "adjustment"].iloc[0] == ""
    assert a["book_return"].iloc[0] == pytest.approx(0.5 * 0.02 - 0.5 * 0.01 - 0.30 - 0.05)
