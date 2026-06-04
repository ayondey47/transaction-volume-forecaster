import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st, pandas as pd
from src.preprocessor import preprocess, flag_outliers

st.set_page_config(page_title="Data — Forecaster", page_icon="📁", layout="wide")
st.title("📁 Load Data")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(BASE, "data", "transactions.csv")

col1, col2 = st.columns(2)
with col1:
    f = st.file_uploader("Upload CSV (columns: ds, y)", type="csv")
with col2:
    if st.button("Load Sample Data (2 years)"):
        df_raw = pd.read_csv(SAMPLE, parse_dates=["ds"])
        st.session_state["raw_df"] = df_raw

if f:
    st.session_state["raw_df"] = pd.read_csv(f, parse_dates=["ds"])

if "raw_df" in st.session_state:
    df = preprocess(st.session_state["raw_df"])
    flags = flag_outliers(df)
    st.session_state["df"] = df
    st.session_state["outlier_flags"] = flags
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Days", len(df))
    col2.metric("Date Range", f"{df['ds'].min().date()} – {df['ds'].max().date()}")
    col3.metric("Anomalies Flagged", int(flags.sum()))
    st.line_chart(df.set_index("ds")["y"])
