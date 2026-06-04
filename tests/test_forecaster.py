import pandas as pd
import pytest
from src.generator import generate_transactions
from src.preprocessor import preprocess
from src.forecaster import fit_forecast, ForecastResult


@pytest.fixture(scope="module")
def clean_df():
    return preprocess(generate_transactions())


def test_returns_forecast_result(clean_df):
    result = fit_forecast(clean_df, horizon=14)
    assert isinstance(result, ForecastResult)

def test_forecast_row_count(clean_df):
    result = fit_forecast(clean_df, horizon=30)
    assert len(result.forecast_df) == 30

def test_forecast_columns(clean_df):
    result = fit_forecast(clean_df, horizon=14)
    assert "ds" in result.forecast_df.columns
    assert "yhat" in result.forecast_df.columns

def test_yhat_lower_leq_yhat(clean_df):
    result = fit_forecast(clean_df, horizon=14)
    if "yhat_lower" in result.forecast_df.columns:
        assert (result.forecast_df["yhat_lower"] <= result.forecast_df["yhat"]).all()

def test_yhat_positive(clean_df):
    result = fit_forecast(clean_df, horizon=14)
    assert (result.forecast_df["yhat"] > 0).all()
