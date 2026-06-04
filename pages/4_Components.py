import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Components — Forecaster", page_icon="🔬", layout="wide")
st.title("🔬 Trend & Seasonality Components")

if "forward_result" not in st.session_state and "forecast_result" not in st.session_state:
    st.warning("Generate a forecast on **3 Forecast** page first.")
    st.stop()

result = st.session_state.get("forward_result") or st.session_state.get("forecast_result")

if result.model_name == "Prophet":
    st.subheader("Prophet Decomposition")
    try:
        import matplotlib
        matplotlib.use("Agg")
        fig = result.model.plot_components(result.model.predict(
            result.model.make_future_dataframe(periods=0)
        ))
        st.pyplot(fig)
    except Exception as e:
        st.info(f"Component plot unavailable: {e}")
else:
    st.subheader("Trend (7-day rolling mean)")
    components = result.components_df
    if "trend" in components.columns:
        st.line_chart(components.set_index("ds")["trend"].dropna())
