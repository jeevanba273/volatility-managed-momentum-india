"""Saving and reloading the stock-level tiers built from NSE files."""
import pandas as pd

from vmm.data import inputs


def test_stock_tiers_round_trip(tmp_path):
    idx = pd.to_datetime(["2009-01-31", "2009-02-28"])
    days = pd.to_datetime(["2009-01-30", "2009-02-02"])
    h = {"weights": pd.DataFrame({"A": [0.5, 0.0], "B": [-0.5, 0.5]}, index=idx),
         "returns": pd.DataFrame({"A": [0.1, None], "B": [0.2, 0.0]}, index=idx)}
    t = {"daily": pd.DataFrame({"F": [0.01, -0.02], "FL": [0.0, 0.01], "FH": [0.0, 0.0]}, index=days),
         "monthly": pd.DataFrame({"F": [0.03, 0.01], "FL": [0.02, 0.0], "FH": [0.01, 0.0]}, index=idx),
         "holdings": {"F": h, "FL": h, "FH": h},
         "counts": pd.DataFrame({"universe": [150, 151]}, index=idx),
         "beta": pd.Series([0.9, 1.1], index=idx)}
    inputs.save_stock_tiers(t, tmp_path)
    back = inputs.load_stock_tiers(tmp_path)
    pd.testing.assert_frame_equal(back["monthly"], t["monthly"], check_freq=False)
    pd.testing.assert_frame_equal(back["holdings"]["F"]["returns"], h["returns"], check_freq=False)
    pd.testing.assert_series_equal(back["beta"], t["beta"], check_freq=False, check_names=False)
    assert back["holdings"]["FH"]["weights"].equals(back["holdings"]["FL"]["weights"])


def test_no_stock_tiers_before_they_are_built(tmp_path):
    assert inputs.load_stock_tiers(tmp_path / "missing") is None
