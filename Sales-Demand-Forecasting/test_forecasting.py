"""Unit tests (fast, no sales.csv needed).  Run:  python -m pytest -q"""
import numpy as np
import pandas as pd

from backtest import cutoffs
from features import HORIZON, add_features, days_to_nearest_diwali
from generate_data import generate
from metrics import bias, wape
from models import moving_average, seasonal_naive


def small_data():
    return generate(n_stores=2, n_items=3, start="2024-01-01", end="2025-06-30", seed=1)


def test_generate_shape_and_values():
    df = small_data()
    days = (pd.Timestamp("2025-06-30") - pd.Timestamp("2024-01-01")).days + 1
    assert len(df) == 2 * 3 * days
    assert (df["units"] >= 0).all()
    assert set(df["on_promo"].unique()) <= {0, 1}


def test_features_do_not_leak_future_sales():
    df = small_data()
    cutoff = pd.Timestamp("2025-05-31")
    before = add_features(df)
    changed = df.copy()
    changed.loc[changed["date"] > cutoff, "units"] = 10_000  # change everything after the cutoff
    after = add_features(changed)
    window = (before["date"] > cutoff) & (before["date"] <= cutoff + pd.Timedelta(days=HORIZON))
    lag_cols = [c for c in before.columns if c.startswith(("lag_", "roll_"))]
    pd.testing.assert_frame_equal(before.loc[window, lag_cols], after.loc[window, lag_cols])


def test_days_to_diwali():
    d = pd.Series(pd.to_datetime(["2024-10-25", "2024-11-01", "2024-11-05", "2024-03-01"]))
    # 2024-03-01 is 110 days after Diwali 2023, so it is clipped to -30
    assert list(days_to_nearest_diwali(d)) == [7, 0, -4, -30]


def test_metrics():
    assert wape([10, 10], [8, 12]) == 0.2
    assert bias([10, 10], [12, 12]) == 0.2
    assert np.isnan(wape([0, 0], [1, 1]))


def test_baselines():
    dates = pd.date_range("2025-01-01", periods=21, freq="D")
    train = pd.DataFrame({"date": dates[:14], "store_id": 1, "item_id": 1, "units": np.arange(14)})
    test = pd.DataFrame({"date": dates[14:], "store_id": 1, "item_id": 1, "units": 0})
    # seasonal naive repeats the last week: days 7..13
    assert list(seasonal_naive(train, test)) == [7, 8, 9, 10, 11, 12, 13]
    assert moving_average(train, test, window=7)[0] == np.mean(np.arange(7, 14))


def test_cutoffs_end_on_last_date():
    last = pd.Timestamp("2025-12-31")
    cs = cutoffs(last, n_folds=3, horizon=28)
    assert cs[-1] + pd.Timedelta(days=28) == last
    assert cs[0] < cs[1] < cs[2]
