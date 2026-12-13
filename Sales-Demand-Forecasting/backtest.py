"""Rolling-origin backtest: forecast 28 days ahead from 3 different cutoff dates and compare models.

Usage:
    python generate_data.py            # once, creates sales.csv
    python backtest.py                 # all models (ETS takes a few minutes)
    python backtest.py --skip-ets      # faster
    python backtest.py --stores 3      # use only the first 3 stores

Outputs (in this folder):
    results.md                 accuracy table per model and fold, plus category breakdown
    results.csv                the same numbers as a table
    forecast_last_fold.png     total daily units: actual vs each model for the latest 28 days
    feature_importance.png     what drives the LightGBM forecast
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from features import FEATURES, HORIZON, add_features  # noqa: E402
from metrics import bias, rmse, wape  # noqa: E402
from models import ets, lightgbm_model, moving_average, seasonal_naive  # noqa: E402

HERE = Path(__file__).resolve().parent
N_FOLDS = 3


def load_data(stores: int | None) -> pd.DataFrame:
    path = HERE / "sales.csv"
    if not path.exists():
        raise SystemExit("sales.csv not found. Run:  python generate_data.py")
    df = pd.read_csv(path, parse_dates=["date"])
    if stores:
        df = df[df["store_id"] <= stores]
    return df


def cutoffs(last_date: pd.Timestamp, n_folds: int = N_FOLDS, horizon: int = HORIZON) -> list[pd.Timestamp]:
    """Cutoff dates so that the last fold ends on the last date in the data."""
    return [last_date - pd.Timedelta(days=horizon * k) for k in range(n_folds, 0, -1)]


def run(stores: int | None, skip_ets: bool) -> pd.DataFrame:
    raw = load_data(stores)
    feat = add_features(raw)
    rows, last_fold_preds, model = [], None, None

    for fold, cutoff in enumerate(cutoffs(raw["date"].max()), start=1):
        end = cutoff + pd.Timedelta(days=HORIZON)
        train = raw[raw["date"] <= cutoff]
        test = raw[(raw["date"] > cutoff) & (raw["date"] <= end)].sort_values(["store_id", "item_id", "date"])
        train_feat = feat[feat["date"] <= cutoff]
        test_feat = feat[(feat["date"] > cutoff) & (feat["date"] <= end)].sort_values(["store_id", "item_id", "date"])

        preds = {"Seasonal naive": seasonal_naive(train, test), "28-day moving average": moving_average(train, test)}
        if not skip_ets:
            t0 = time.time()
            preds["Holt-Winters (ETS)"] = ets(train, test)
            print(f"  fold {fold}: ETS done in {time.time() - t0:.0f}s")
        preds["LightGBM (global)"], model = lightgbm_model(train_feat, test_feat)

        y = test["units"].to_numpy()
        for name, p in preds.items():
            rows.append({"fold": fold, "cutoff": cutoff.date(), "model": name,
                         "WAPE": wape(y, p), "bias": bias(y, p), "RMSE": rmse(y, p)})
            print(f"fold {fold} ({cutoff.date()})  {name:<24} WAPE {wape(y, p):.3f}")
        last_fold_preds = (test.assign(**{name: p for name, p in preds.items()}), list(preds))

    results = pd.DataFrame(rows)
    write_outputs(results, last_fold_preds, model)
    return results


def write_outputs(results: pd.DataFrame, last_fold, model) -> None:
    results.to_csv(HERE / "results.csv", index=False)
    summary = (results.groupby("model")[["WAPE", "bias", "RMSE"]].mean()
               .sort_values("WAPE").round(3))
    baseline = summary.loc["Seasonal naive", "WAPE"]
    summary["WAPE vs seasonal naive"] = ((summary["WAPE"] / baseline - 1) * 100).round(1).astype(str) + "%"

    test, names = last_fold
    by_cat = pd.DataFrame({name: test.groupby("category").apply(lambda g, n=name: wape(g["units"], g[n]))
                           for name in names}).round(3)

    lines = ["# Backtest results", "",
             f"{N_FOLDS} rolling folds, each forecasting {HORIZON} days ahead at store x item x day level.", "",
             "## Average over folds (lower WAPE is better)", "", summary.to_markdown(), "",
             "## WAPE by category (latest fold)", "", by_cat.to_markdown(), "",
             "## Every fold", "", results.round(3).to_markdown(index=False), ""]
    (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")

    daily = test.groupby("date")[["units"] + names].sum()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily.index, daily["units"], color="black", linewidth=2.5, label="Actual")
    for name in names:
        ax.plot(daily.index, daily[name], linewidth=1.5, label=name)
    ax.set_title(f"Total daily units: actual vs forecast (latest {HORIZON} days)")
    ax.set_ylabel("Units")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "forecast_last_fold.png", dpi=130)
    plt.close(fig)

    if model is not None:
        imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES).sort_values()
        fig, ax = plt.subplots(figsize=(8, 6))
        (imp / imp.sum()).plot.barh(ax=ax, color="#2b6cb0")
        ax.set_title("LightGBM feature importance (share of total gain)")
        fig.tight_layout()
        fig.savefig(HERE / "feature_importance.png", dpi=130)
        plt.close(fig)
    print("\nWrote results.md, results.csv, forecast_last_fold.png, feature_importance.png")
    print(summary.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", type=int, default=None, help="use only the first N stores")
    ap.add_argument("--skip-ets", action="store_true", help="skip the slower per-series ETS model")
    args = ap.parse_args()
    run(args.stores, args.skip_ets)
