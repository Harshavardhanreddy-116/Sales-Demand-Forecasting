# Sales Demand Forecasting: 28 days ahead, store × product × day

Forecasts daily unit sales for 10 stores × 50 products, 28 days ahead, and compares four
approaches in an honest **rolling-origin backtest**: two baselines retailers actually use, a
classical time-series model and a global machine-learning model.

Why it matters: a store that forecasts too low runs out of stock and loses sales; one that
forecasts too high ties up cash in inventory. Every point of forecast error is money.

## Data
`generate_data.py` creates a **synthetic** dataset (2023-01-01 to 2025-12-31, about 548,000 rows)
with patterns seen in Indian retail:
- weekly rhythm (Saturday and Sunday peaks)
- yearly seasonality
- a two-week **pre-Diwali surge** (Diwali dates differ every year, so the model must learn them
  from a `days_to_diwali` feature rather than from the month)
- planned promotions (about 8% of days) with a 30 to 80% lift
- slow growth per product and Poisson noise

Columns: `date, store_id, item_id, category, price, on_promo, units`.

## Models
| Model | Idea |
|---|---|
| Seasonal naive | Same weekday last week. The baseline every forecast must beat |
| 28-day moving average | Average of the last four weeks |
| Holt-Winters (ETS) | Exponential smoothing per series with damped trend and weekly seasonality |
| LightGBM (global) | One gradient-boosting model for all 500 series, Tweedie loss for count data |

LightGBM features: lags of 28 to 49 days and 364 days, rolling means (7, 28, 91 days) and a
rolling standard deviation, calendar features, `days_to_diwali`, planned promotion flag, price,
store, product and category.

## No leakage
This is a **direct 28-day forecast**: every lag and rolling feature is shifted by at least 28
days, so a forecast only uses sales known on the forecast date. `test_forecasting.py` proves it:
it changes every sale after the cutoff to 10,000 and checks that none of the features for the
forecast window change.

## Evaluation
- **Rolling origin:** 3 folds, each trains on everything before a cutoff and forecasts the next
  28 days. The last fold ends on the last day of data.
- **WAPE** (total absolute error / total units) as the main metric. MAPE is avoided because it
  explodes on low-selling days.
- **Bias** to show whether a model over-stocks (positive) or under-stocks (negative).
- WAPE by category, plus a chart of total daily units against each model's forecast.

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python generate_data.py           # creates sales.csv
python backtest.py                # all models; ETS takes a few minutes
python backtest.py --skip-ets     # faster
python -m pytest -q               # unit tests
```

The backtest writes:
- `results.md` and `results.csv`: WAPE, bias and RMSE per model and fold, and WAPE by category
- `forecast_last_fold.png`: actual vs forecast for the latest 28 days
- `feature_importance.png`: what drives the LightGBM forecast

## What to look for in the results
- How much LightGBM reduces WAPE compared with the seasonal naive baseline, and whether it does
  so in every fold (a model that only wins once is not reliable).
- Bias close to zero. A model with low WAPE but strong negative bias will cause stock-outs.
- The Diwali weeks: baselines that only look at recent weeks cannot anticipate the surge, while
  `days_to_diwali` and `lag_364` let LightGBM see it coming.

## Files
| File | Purpose |
|---|---|
| `generate_data.py` | Builds the synthetic sales dataset |
| `features.py` | Leakage-safe lag, rolling and calendar features |
| `models.py` | Seasonal naive, moving average, Holt-Winters and LightGBM |
| `metrics.py` | WAPE, bias, RMSE |
| `backtest.py` | Rolling-origin backtest, results table and charts |
| `test_forecasting.py` | Unit tests, including the leakage test |
