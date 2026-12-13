"""Forecast accuracy metrics used in retail planning."""
from __future__ import annotations

import numpy as np


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error: total absolute error / total actual units.
    Preferred over MAPE in retail because it does not explode on low-selling days."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    total = actual.sum()
    return float(np.abs(actual - forecast).sum() / total) if total else float("nan")


def bias(actual, forecast) -> float:
    """Positive = over-forecast (excess stock), negative = under-forecast (stock-outs)."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    total = actual.sum()
    return float((forecast - actual).sum() / total) if total else float("nan")


def rmse(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))
