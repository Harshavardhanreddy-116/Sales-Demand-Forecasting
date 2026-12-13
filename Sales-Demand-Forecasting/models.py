"""Forecasting models. Each takes the training history and the rows to forecast and
returns one prediction per test row (same order as `test`).

- seasonal_naive : same weekday last week (the standard baseline in retail)
- moving_average : mean of the last 28 days
- ets            : Holt-Winters exponential smoothing per series (weekly seasonality)
- lightgbm       : one global gradient-boosting model across all stores and items
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from features import CATEGORICAL, FEATURES, KEYS


def seasonal_naive(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    last_date = train["date"].max()
    last_week = train[train["date"] > last_date - pd.Timedelta(days=7)].copy()
    last_week["dow"] = last_week["date"].dt.dayofweek
    lookup = last_week.set_index(KEYS + ["dow"])["units"]
    idx = pd.MultiIndex.from_arrays([test["store_id"], test["item_id"], test["date"].dt.dayofweek])
    return lookup.reindex(idx).fillna(0).to_numpy(dtype=float)


def moving_average(train: pd.DataFrame, test: pd.DataFrame, window: int = 28) -> np.ndarray:
    last_date = train["date"].max()
    recent = train[train["date"] > last_date - pd.Timedelta(days=window)]
    means = recent.groupby(KEYS)["units"].mean()
    idx = pd.MultiIndex.from_arrays([test["store_id"], test["item_id"]])
    return means.reindex(idx).fillna(0).to_numpy(dtype=float)


def ets(train: pd.DataFrame, test: pd.DataFrame, history_days: int = 365) -> np.ndarray:
    """Additive Holt-Winters with weekly seasonality, fitted per store-item series."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    last_date = train["date"].max()
    recent = train[train["date"] > last_date - pd.Timedelta(days=history_days)]
    horizon_dates = np.sort(test["date"].unique())
    preds = {}
    for key, series in recent.groupby(KEYS):
        y = series.sort_values("date")["units"].astype(float).to_numpy()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                           seasonal_periods=7, initialization_method="estimated").fit()
            fc = fit.forecast(len(horizon_dates))
        except Exception:  # fall back to the weekly pattern of the last week
            fc = np.resize(y[-7:], len(horizon_dates))
        for day, value in zip(horizon_dates, fc):
            preds[(key[0], key[1], pd.Timestamp(day))] = max(float(value), 0.0)
    keys = zip(test["store_id"], test["item_id"], test["date"])
    return np.array([preds.get((s, i, pd.Timestamp(d)), 0.0) for s, i, d in keys])


def lightgbm_model(train_feat: pd.DataFrame, test_feat: pd.DataFrame, seed: int = 42):
    """Global LightGBM with a Tweedie loss (suits count data with many small values and zeros).
    Returns (predictions, fitted model)."""
    import lightgbm as lgb

    train_feat = train_feat.dropna(subset=["lag_364"])  # need a full year of history for each row
    params = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05,
                  num_leaves=63, min_child_samples=50, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, n_estimators=600, random_state=seed, verbose=-1)
    model = lgb.LGBMRegressor(**params)
    model.fit(train_feat[FEATURES], train_feat["units"], categorical_feature=CATEGORICAL)
    preds = np.clip(model.predict(test_feat[FEATURES]), 0, None)
    return preds, model
