import streamlit as st
st.set_page_config(page_title="Transaction Volume Forecaster", page_icon="📉", layout="wide")
st.title("📉 Transaction Volume Forecaster")
st.markdown("Forecast daily transaction volumes with Prophet + trend/seasonality decomposition.")
st.page_link("pages/1_Data.py", label="Load data →", icon="📁")
