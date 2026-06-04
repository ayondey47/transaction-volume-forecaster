import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
from src.forecaster import fit_forecast
from src.evaluator import evaluate

st.set_page_config(page_title="Train — Forecaster", page_icon="🔧", layout="wide")
st.title("🔧 Train & Evaluate")

if "df" not in st.session_state:
    st.warning("Load data on **1 Data** page first.")
    st.stop()

df = st.session_state["df"]
holdout = st.slider("Holdout window (days)", 14, 60, 30)
train_df = df.iloc[:-holdout]
test_df = df.iloc[-holdout:]

if st.button("Fit Model", type="primary"):
    with st.spinner("Fitting model…"):
        result = fit_forecast(train_df, horizon=holdout)
        actual = test_df["y"].reset_index(drop=True)
        predicted = result.forecast_df["yhat"].reset_index(drop=True)
        n = min(len(actual), len(predicted))
        eval_result = evaluate(actual[:n], predicted[:n])
        st.session_state["forecast_result"] = result
        st.session_state["eval_result"] = eval_result

    st.success(f"Model: {result.model_name}")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAPE", f"{eval_result.mape:.2f}%")
    c2.metric("RMSE", f"{eval_result.rmse:,.0f}")
    c3.metric("MAE", f"{eval_result.mae:,.0f}")

    import pandas as pd
    comp = pd.DataFrame({
        "Actual": actual.values,
        "Predicted": predicted.values[:len(actual)],
    })
    st.subheader("Holdout: Actual vs Predicted")
    st.line_chart(comp)
