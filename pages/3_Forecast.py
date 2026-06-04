import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
from src.forecaster import fit_forecast
import pandas as pd

st.set_page_config(page_title="Forecast — Forecaster", page_icon="🔮", layout="wide")
st.title("🔮 Forward Forecast")

if "df" not in st.session_state:
    st.warning("Load data on **1 Data** page first.")
    st.stop()

horizon = st.select_slider("Forecast horizon (days)", [7, 14, 30, 60, 90], value=30)

if st.button("Generate Forecast", type="primary"):
    with st.spinner(f"Forecasting {horizon} days ahead…"):
        result = fit_forecast(st.session_state["df"], horizon=horizon)
    st.session_state["forward_result"] = result
    df = result.forecast_df
    st.success(f"Forecast generated using {result.model_name}")
    show_ci = st.checkbox("Show confidence intervals", value=True)
    chart_data = df.set_index("ds")[["yhat"]]
    if show_ci and "yhat_lower" in df.columns:
        chart_data["yhat_lower"] = df["yhat_lower"].values
        chart_data["yhat_upper"] = df["yhat_upper"].values
    st.line_chart(chart_data)
    st.download_button("Download Forecast CSV", df.to_csv(index=False).encode(), "forecast.csv", "text/csv")
