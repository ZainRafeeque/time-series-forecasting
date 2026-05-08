"""Streamlit demo for the Prophet time-series forecasting pipeline.

Run locally:
    streamlit run app_streamlit.py

Deploy to Streamlit Cloud:
    1. Push this repo to GitHub
    2. Go to https://share.streamlit.io and connect the repo
    3. Set main file to: app_streamlit.py
    4. Pick Python 3.11
"""

from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st

from prophet_pipeline import (
    calculate_metrics,
    generate_sample_data,
    load_csv_data,
    load_json_data,
    make_forecast,
    train_prophet_model,
)

st.set_page_config(
    page_title="Prophet Forecasting Pipeline",
    page_icon="📈",
    layout="wide",
)

# ============================================================
# Sidebar - data + hyperparameters
# ============================================================
st.sidebar.title("Forecast configuration")

source = st.sidebar.radio(
    "Data source",
    ["Sample (synthetic)", "Upload CSV", "Upload JSON"],
)

st.sidebar.subheader("Forecast horizon")
horizon = st.sidebar.slider("Periods ahead", 7, 730, 90)
freq = st.sidebar.selectbox("Frequency", ["D", "W", "M"], index=0,
                            help="D=daily, W=weekly, M=monthly")

st.sidebar.subheader("Hyperparameters")
changepoint_prior = st.sidebar.slider(
    "Changepoint prior scale", 0.001, 0.5, 0.05, 0.005,
    help="Higher = more flexible trend; lower = smoother trend",
)
seasonality_prior = st.sidebar.slider(
    "Seasonality prior scale", 0.01, 20.0, 10.0, 0.5,
    help="Higher = more flexible seasonality",
)
seasonality_mode = st.sidebar.selectbox(
    "Seasonality mode", ["additive", "multiplicative"], index=0,
)
yearly = st.sidebar.checkbox("Yearly seasonality", value=True)
weekly = st.sidebar.checkbox("Weekly seasonality", value=True)
daily = st.sidebar.checkbox("Daily seasonality", value=False)
country = st.sidebar.text_input("Country holidays (e.g. AE, US, IN)", value="",
                                help="Leave blank to skip; use a 2-letter ISO code")

# ============================================================
# Main pane
# ============================================================
st.title("📈 Time-Series Forecasting with Prophet")
st.caption(
    "Production-grade Prophet pipeline: configurable seasonality + changepoint controls, "
    "MAE / MAPE / RMSE evaluation, and JSON-based I/O. Originally built during an AI "
    "internship at Direct Axis Technologies, Dubai."
)

# Load data
df = None
if source == "Sample (synthetic)":
    sample = generate_sample_data()
    df = load_json_data(json_data=sample)
    st.info(f"Using synthetic data: {len(df)} daily points from "
            f"{df['ds'].min().date()} to {df['ds'].max().date()}.")
elif source == "Upload CSV":
    file = st.file_uploader("Upload a CSV with 'date' and 'value' columns",
                            type=["csv"])
    if file is not None:
        with open("/tmp/_upload.csv", "wb") as f:
            f.write(file.read())
        try:
            df = load_csv_data("/tmp/_upload.csv")
            st.success(f"Loaded {len(df)} rows.")
        except Exception as e:
            st.error(f"Failed to parse CSV: {e}")
elif source == "Upload JSON":
    file = st.file_uploader("Upload a JSON list of {date, value} objects",
                            type=["json"])
    if file is not None:
        try:
            data = json.load(file)
            df = load_json_data(json_data=data)
            st.success(f"Loaded {len(df)} rows.")
        except Exception as e:
            st.error(f"Failed to parse JSON: {e}")

if df is None:
    st.stop()

# ============================================================
# Train + forecast
# ============================================================
with st.spinner("Training Prophet model + generating forecast..."):
    model = train_prophet_model(
        df,
        changepoint_prior_scale=changepoint_prior,
        seasonality_prior_scale=seasonality_prior,
        seasonality_mode=seasonality_mode,
        yearly_seasonality=yearly,
        weekly_seasonality=weekly,
        daily_seasonality=daily,
        country_holidays=country.strip() or None,
    )
    forecast = make_forecast(model, periods=horizon, freq=freq)
    metrics = calculate_metrics(df, forecast)

# ============================================================
# Metrics
# ============================================================
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows trained on", f"{len(df):,}")
col2.metric("MAE",  f"{metrics['MAE']:.2f}"   if pd.notna(metrics['MAE'])  else "—")
col3.metric("MAPE", f"{metrics['MAPE']:.2f}%" if pd.notna(metrics['MAPE']) else "—")
col4.metric("RMSE", f"{metrics['RMSE']:.2f}"  if pd.notna(metrics['RMSE']) else "—")

# ============================================================
# Forecast plot
# ============================================================
st.subheader("Forecast")
fig1 = model.plot(forecast)
st.pyplot(fig1)

# ============================================================
# Components
# ============================================================
st.subheader("Components (trend, seasonality, holidays)")
fig2 = model.plot_components(forecast)
st.pyplot(fig2)

# ============================================================
# Tabular forecast + download
# ============================================================
st.subheader("Future predictions")
future_only = forecast[forecast["ds"] > df["ds"].max()][
    ["ds", "yhat", "yhat_lower", "yhat_upper"]
].copy()
future_only["ds"] = future_only["ds"].dt.strftime("%Y-%m-%d")
future_only.columns = ["Date", "Forecast", "Lower 95%", "Upper 95%"]
st.dataframe(future_only, use_container_width=True, hide_index=True)

csv_buf = io.StringIO()
future_only.to_csv(csv_buf, index=False)
st.download_button(
    "Download forecast as CSV",
    csv_buf.getvalue(),
    file_name="forecast.csv",
    mime="text/csv",
)

st.caption("Built by Mohammed Zain Rafeeque · "
           "github.com/ZainRafeeque · "
           "portfoliozain-cwg6.vercel.app")
