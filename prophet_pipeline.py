"""Time-series forecasting pipeline using Facebook Prophet.

Originally built during the AI internship at Direct Axis Technologies (Dubai)
for financial-workflow forecasting. This module exposes clean, importable
functions for:

    1. Data loading (JSON file, JSON string, in-memory list/dict)
    2. Prophet model training with configurable seasonality and trend controls
    3. Multi-horizon forecasting (daily / weekly / monthly)
    4. Evaluation metrics (MAE, MAPE, RMSE)
    5. Visualization (forecast + components plots)
    6. Result export (JSON)
    7. Cross-validation
    8. Grid-search hyperparameter tuning

Run the demo end-to-end:
    python prophet_pipeline.py
"""

from __future__ import annotations

import json
import warnings
from itertools import product
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet

warnings.filterwarnings("ignore")


# ============================================================
# 1. Sample data generation (replace with your real source)
# ============================================================
def generate_sample_data(start: str = "2022-01-01", end: str = "2024-01-01",
                         seed: int = 42) -> list[dict]:
    """Generate a synthetic daily series with trend + yearly seasonality + noise."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, end=end, freq="D")
    trend = np.linspace(100, 200, len(dates))
    seasonal = 10 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)
    noise = rng.normal(0, 5, len(dates))
    values = trend + seasonal + noise

    return [
        {"date": d.strftime("%Y-%m-%d"), "value": float(v)}
        for d, v in zip(dates, values)
    ]


# ============================================================
# 2. Data loading
# ============================================================
def load_json_data(json_path: Optional[str] = None,
                   json_string: Optional[str] = None,
                   json_data: Optional[list] = None) -> pd.DataFrame:
    """Load time-series data from a JSON file, JSON string, or Python list/dict.

    Source records must each have a `date` (ISO 8601) and `value` (float) field.
    The frame is returned with Prophet's required column names: `ds` and `y`.
    """
    if json_path is not None:
        with open(json_path, "r") as f:
            data = json.load(f)
    elif json_string is not None:
        data = json.loads(json_string)
    elif json_data is not None:
        data = json_data
    else:
        raise ValueError("Provide one of: json_path, json_string, json_data")

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={"date": "ds", "value": "y"})
    return df.sort_values("ds").reset_index(drop=True)


def load_csv_data(csv_path: str, date_col: str = "date",
                  value_col: str = "value") -> pd.DataFrame:
    """Convenience loader for CSV files with arbitrary column names."""
    df = pd.read_csv(csv_path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.rename(columns={date_col: "ds", value_col: "y"})
    return df.sort_values("ds").reset_index(drop=True)


# ============================================================
# 3. Model training
# ============================================================
def train_prophet_model(df: pd.DataFrame,
                        changepoint_prior_scale: float = 0.05,
                        seasonality_prior_scale: float = 10.0,
                        holidays_prior_scale: float = 10.0,
                        seasonality_mode: str = "additive",
                        yearly_seasonality: bool = True,
                        weekly_seasonality: bool = True,
                        daily_seasonality: bool = False,
                        country_holidays: Optional[str] = None) -> Prophet:
    """Train a Prophet model with configurable hyperparameters."""
    model = Prophet(
        changepoint_prior_scale=changepoint_prior_scale,
        seasonality_prior_scale=seasonality_prior_scale,
        holidays_prior_scale=holidays_prior_scale,
        seasonality_mode=seasonality_mode,
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=weekly_seasonality,
        daily_seasonality=daily_seasonality,
        interval_width=0.95,
    )
    if country_holidays:
        model.add_country_holidays(country_name=country_holidays)
    model.fit(df)
    return model


# ============================================================
# 4. Forecasting
# ============================================================
def make_forecast(model: Prophet, periods: int = 90,
                  freq: str = "D") -> pd.DataFrame:
    """Generate future predictions with the trained model.

    Args:
        periods: number of future periods to project
        freq: pandas frequency string ('D', 'W', 'M', etc.)
    """
    future = model.make_future_dataframe(periods=periods, freq=freq)
    return model.predict(future)


# ============================================================
# 5. Evaluation
# ============================================================
def calculate_metrics(df: pd.DataFrame, forecast: pd.DataFrame) -> dict:
    """Compute MAE, MAPE, and RMSE on the historical (in-sample) period."""
    hist = forecast[forecast["ds"] <= df["ds"].max()]
    merged = pd.merge(df, hist[["ds", "yhat", "yhat_lower", "yhat_upper"]], on="ds")

    if merged.empty:
        return {"MAE": float("nan"), "MAPE": float("nan"), "RMSE": float("nan")}

    err = merged["y"] - merged["yhat"]
    nonzero_y = merged[merged["y"] != 0]
    mape_err = (nonzero_y["y"] - nonzero_y["yhat"]) / nonzero_y["y"]
    return {
        "MAE": float(np.mean(np.abs(err))),
        "MAPE": float(np.mean(np.abs(mape_err)) * 100) if not nonzero_y.empty else float("nan"),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
    }


# ============================================================
# 6. Visualization
# ============================================================
def plot_forecast(model: Prophet, forecast: pd.DataFrame,
                  show: bool = True) -> tuple[plt.Figure, plt.Figure]:
    """Render the forecast and component plots. Returns the two figures."""
    fig1 = model.plot(forecast)
    plt.title("Time-Series Forecast")
    plt.xlabel("Date")
    plt.ylabel("Value")
    fig2 = model.plot_components(forecast)
    if show:
        plt.show()
    return fig1, fig2


# ============================================================
# 7. Export
# ============================================================
def export_results(forecast: pd.DataFrame,
                   output_path: str = "forecast_results.json") -> list[dict]:
    """Export forecast (ds, yhat, yhat_lower, yhat_upper) as JSON."""
    out = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    out["ds"] = out["ds"].dt.strftime("%Y-%m-%d")
    rows = out.to_dict("records")
    with open(output_path, "w") as f:
        json.dump(rows, f, indent=2)
    return rows


# ============================================================
# 8. Cross-validation
# ============================================================
def cross_validate_model(model: Prophet, initial: str = "730 days",
                         period: str = "180 days",
                         horizon: str = "90 days") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Prophet's built-in time-series CV and return (cv_results, performance)."""
    from prophet.diagnostics import cross_validation, performance_metrics
    cv = cross_validation(model, initial=initial, period=period, horizon=horizon)
    perf = performance_metrics(cv)
    return cv, perf


# ============================================================
# 9. Hyperparameter tuning (grid search)
# ============================================================
def tune_hyperparameters(df: pd.DataFrame,
                         param_grid: Optional[dict] = None) -> tuple[dict, list[dict]]:
    """Brute-force search over a parameter grid; rank by in-sample MAE.

    For production-grade tuning, swap the in-sample MAE for cross-validated MAE
    via `cross_validate_model`. The in-sample score is used here so the demo
    runs in seconds.
    """
    grid = param_grid or {
        "changepoint_prior_scale": [0.001, 0.01, 0.1, 0.5],
        "seasonality_prior_scale": [0.01, 0.1, 1.0, 10.0],
        "seasonality_mode": ["additive", "multiplicative"],
    }
    combos = [dict(zip(grid.keys(), v)) for v in product(*grid.values())]

    results = []
    for params in combos:
        m = Prophet(**params)
        m.fit(df)
        f = m.predict(df)
        mae = float(np.mean(np.abs(df["y"] - f["yhat"])))
        results.append({**params, "mae": mae})

    best = min(results, key=lambda r: r["mae"])
    return best, results


# ============================================================
# 10. End-to-end demo pipeline
# ============================================================
def run_demo() -> dict:
    """End-to-end demo: generate -> train -> forecast -> evaluate -> export."""
    print("[1/6] Generating sample data...")
    sample = generate_sample_data()
    df = load_json_data(json_data=sample)
    print(f"      Loaded {len(df)} rows from {df['ds'].min().date()} to {df['ds'].max().date()}")

    print("[2/6] Training Prophet model...")
    model = train_prophet_model(df, changepoint_prior_scale=0.05, seasonality_mode="additive")

    print("[3/6] Forecasting 90 days ahead...")
    forecast = make_forecast(model, periods=90, freq="D")

    print("[4/6] Calculating in-sample metrics...")
    metrics = calculate_metrics(df, forecast)
    for k, v in metrics.items():
        print(f"      {k}: {v:.2f}")

    print("[5/6] Exporting forecast to forecast_results.json...")
    export_results(forecast)

    print("[6/6] Sample of future predictions:")
    future_only = forecast[forecast["ds"] > df["ds"].max()].head()
    print(future_only[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_string(index=False))

    return {"model": model, "forecast": forecast, "metrics": metrics}


if __name__ == "__main__":
    run_demo()
