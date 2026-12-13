"""Feature engineering for a 28-day-ahead (direct) demand forecast.

Every lag and rolling feature is shifted by at least the forecast horizon, so a row's
features only use sales that were known on the forecast date. This is what makes the
backtest honest: there is no leakage from the period being forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 28
DIWALI_DATES = ["2023-11-12", "2024-11-01", "2025-10-20", "2026-11-08"]
KEYS = ["store_id", "item_id"]

FEATURES = [
    "store_id", "item_id", "category_code", "price", "on_promo",
    "dow", "month", "dayofyear", "weekofyear", "is_weekend", "days_to_diwali",
    "lag_28", "lag_35", "lag_42", "lag_49", "lag_364",
    "roll_mean_7", "roll_mean_28", "roll_mean_91", "roll_std_28",
]
CATEGORICAL = ["store_id", "item_id", "category_code"]


def days_to_nearest_diwali(dates: pd.Series) -> np.ndarray:
    """Signed days until the nearest Diwali (negative = after it), clipped to [-30, 60]."""
    values = dates.to_numpy(dtype="datetime64[ns]")
    diwali = pd.to_datetime(DIWALI_DATES).to_numpy(dtype="datetime64[ns]")
    diffs = np.stack([(d - values) / np.timedelta64(1, "D") for d in diwali])  # (n_diwali, n_rows)
    nearest = diffs[np.abs(diffs).argmin(axis=0), np.arange(len(values))]
    return np.clip(nearest, -30, 60).astype(int)


def add_features(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Return a copy of df (one row per store, item and day) with model features added."""
    out = df.sort_values(KEYS + ["date"]).reset_index(drop=True).copy()
    out["date"] = pd.to_datetime(out["date"])
    grouped = out.groupby(KEYS, sort=False)["units"]

    for lag in (horizon, horizon + 7, horizon + 14, horizon + 21, 364):
        out[f"lag_{lag}"] = grouped.shift(lag)

    known = grouped.shift(horizon)  # the latest value that is known on the forecast date
    known_groups = known.groupby([out["store_id"], out["item_id"]], sort=False)
    for window in (7, 28, 91):
        out[f"roll_mean_{window}"] = known_groups.transform(lambda s, w=window: s.rolling(w, min_periods=1).mean())
    out["roll_std_28"] = known_groups.transform(lambda s: s.rolling(28, min_periods=2).std())

    d = out["date"]
    out["dow"] = d.dt.dayofweek
    out["month"] = d.dt.month
    out["dayofyear"] = d.dt.dayofyear
    out["weekofyear"] = d.dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["days_to_diwali"] = days_to_nearest_diwali(d)
    out["category_code"] = out["category"].astype("category").cat.codes
    return out
