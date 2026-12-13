"""Generate a synthetic daily sales dataset: 10 stores x 50 products, 2023-01-01 to 2025-12-31.

The data is synthetic but built from patterns seen in Indian retail:
weekly rhythm (weekend peaks), yearly seasonality, a pre-Diwali shopping surge,
planned promotions, slow item-level growth and Poisson noise.

Usage:  python generate_data.py          -> writes sales.csv (about 548,000 rows)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import DIWALI_DATES

SEED = 42
CATEGORIES = ["Grocery", "Personal Care", "Home", "Electronics", "Apparel"]
WEEKLY_PATTERN = np.array([0.90, 0.85, 0.90, 0.95, 1.05, 1.25, 1.20])  # Mon..Sun


def generate(n_stores: int = 10, n_items: int = 50, start: str = "2023-01-01",
             end: str = "2025-12-31", seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    t = np.arange(len(dates))
    weekly = WEEKLY_PATTERN[dates.dayofweek.to_numpy()]
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (dates.dayofyear.to_numpy() - 80) / 365.25)

    festive = np.ones(len(dates))
    for day in DIWALI_DATES:
        days_from = (dates - pd.Timestamp(day)).days.to_numpy()
        festive *= np.where((days_from >= -14) & (days_from <= 2), 1.6, 1.0)  # 2-week pre-Diwali surge

    frames = []
    for store in range(1, n_stores + 1):
        store_scale = rng.uniform(0.6, 1.6)
        for item in range(1, n_items + 1):
            base = rng.gamma(2.0, 6.0) * store_scale
            growth = 1 + rng.normal(0.0003, 0.0002) * t
            promo = rng.random(len(dates)) < 0.08
            promo_lift = np.where(promo, rng.uniform(1.3, 1.8), 1.0)
            mean_units = np.clip(base * growth * weekly * yearly * festive * promo_lift, 0, None)
            frames.append(pd.DataFrame({
                "date": dates,
                "store_id": store,
                "item_id": item,
                "category": CATEGORIES[(item - 1) % len(CATEGORIES)],
                "price": float(round(rng.uniform(50, 2000))),
                "on_promo": promo.astype(int),
                "units": rng.poisson(mean_units),
            }))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = generate()
    df.to_csv("sales.csv", index=False)
    print(f"Wrote sales.csv: {len(df):,} rows, {df['store_id'].nunique()} stores, "
          f"{df['item_id'].nunique()} items, {df['date'].min().date()} to {df['date'].max().date()}")
