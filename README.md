# Time-Series Forecasting Pipeline

Production-grade Prophet pipeline for univariate time-series forecasting, with configurable seasonality and changepoint controls, full MAE / MAPE / RMSE evaluation, cross-validation, and grid-search hyperparameter tuning. Wrapped in a Streamlit web app so anyone can drop in a CSV and get a forecast.

> Originally built during the AI internship at **Direct Axis Technologies, Dubai** for financial-workflow forecasting. Open-sourced as a clean, generic pipeline template.

## Live demo

> _Streamlit Cloud URL goes here once deployed._
>
> Deploy in 2 minutes: see [Deploy to Streamlit Cloud](#deploy-to-streamlit-cloud) below.

## What's in the box

| File | Purpose |
|---|---|
| `prophet_pipeline.py` | Importable pipeline. 10 functions covering data loading, training, forecasting, metrics, plots, export, cross-validation, and hyperparameter grid search. |
| `app_streamlit.py` | Interactive Streamlit web app. Upload CSV/JSON or use the synthetic sample, configure seasonality + changepoint, see forecast + components + metrics, download results as CSV. |
| `data/sample_data.json` | Tiny illustrative dataset. The pipeline also ships a synthetic-data generator with configurable trend + seasonality + noise. |
| `requirements.txt` | `prophet`, `pandas`, `numpy`, `matplotlib`, `streamlit`. |

## Pipeline capabilities

- **Data loading** — JSON file / JSON string / Python list / CSV with arbitrary column names
- **Configurable Prophet training** — `changepoint_prior_scale`, `seasonality_prior_scale`, `holidays_prior_scale`, `seasonality_mode` (additive / multiplicative), yearly / weekly / daily seasonality toggles, country-specific holidays
- **Forecasting** — daily, weekly, or monthly horizons of any length
- **Evaluation** — MAE, MAPE, RMSE on the in-sample period
- **Visualization** — forecast plot + components decomposition (trend, yearly, weekly, holidays)
- **Cross-validation** — Prophet's built-in time-series CV with configurable `initial`, `period`, `horizon`
- **Hyperparameter tuning** — grid search over `changepoint_prior_scale`, `seasonality_prior_scale`, `seasonality_mode`
- **Export** — JSON forecast (`ds`, `yhat`, `yhat_lower`, `yhat_upper`) for downstream pipelines

## Quick start (local)

```bash
git clone https://github.com/ZainRafeeque/time-series-forecasting.git
cd time-series-forecasting

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

Run the end-to-end demo (synthetic data → train → forecast → metrics → JSON export):

```bash
python prophet_pipeline.py
```

Run the Streamlit web app:

```bash
streamlit run app_streamlit.py
```

Open the URL Streamlit prints (default `http://localhost:8501`).

## Use the pipeline as a library

```python
from prophet_pipeline import (
    load_json_data, train_prophet_model, make_forecast,
    calculate_metrics, export_results, tune_hyperparameters,
)

# 1. Load
df = load_json_data(json_path="data/your_series.json")

# 2. Train
model = train_prophet_model(
    df,
    changepoint_prior_scale=0.05,
    seasonality_mode="additive",
    country_holidays="AE",   # optional: UAE holidays
)

# 3. Forecast 180 days ahead
forecast = make_forecast(model, periods=180, freq="D")

# 4. Evaluate
metrics = calculate_metrics(df, forecast)
print(metrics)  # {'MAE': ..., 'MAPE': ..., 'RMSE': ...}

# 5. Export
export_results(forecast, output_path="forecast.json")

# 6. Optional: hyperparameter tuning
best_params, all_results = tune_hyperparameters(df)
print("Best params:", best_params)
```

## Input data format

### JSON
```json
[
  {"date": "2022-01-01", "value": 102.5},
  {"date": "2022-01-02", "value": 103.1}
]
```

### CSV
```csv
date,value
2022-01-01,102.5
2022-01-02,103.1
```

The CSV loader accepts arbitrary column names — pass them as kwargs:

```python
df = load_csv_data("sales.csv", date_col="day", value_col="revenue")
```

## Deploy to Streamlit Cloud

1. **Push this repo to GitHub** (already done if you're reading this on GitHub).
2. Sign in at <https://share.streamlit.io> with your GitHub account.
3. Click **New app** → pick this repo (`ZainRafeeque/time-series-forecasting`).
4. **Branch:** `main` · **Main file path:** `app_streamlit.py` · **Python:** 3.11
5. Click **Deploy**.

First build takes ~3 minutes (Prophet pulls Stan, which is heavy). Subsequent rebuilds are fast.

## Tech stack

- **Python 3.10+** — works on 3.10 / 3.11 / 3.12
- **Prophet 1.1+** — Facebook's additive time-series model with built-in seasonality and holiday handling
- **pandas / NumPy / matplotlib** — standard data + plotting
- **Streamlit** — for the interactive web demo

## Roadmap (production hardening)

- [ ] Replace in-sample MAE in `tune_hyperparameters` with cross-validated MAE
- [ ] Add anomaly detection on residuals
- [ ] Add multi-series batch forecasting (one row per series)
- [ ] Add support for external regressors (price, weather, marketing spend)
- [ ] Add unit tests + CI

## Author

**Mohammed Zain Rafeeque** — AI Engineer, Dubai
- Portfolio: <https://portfoliozain-cwg6.vercel.app>
- GitHub: <https://github.com/ZainRafeeque>
- LinkedIn: <https://linkedin.com/in/zain-rafeeque/>

## License

MIT — see [LICENSE](LICENSE).
