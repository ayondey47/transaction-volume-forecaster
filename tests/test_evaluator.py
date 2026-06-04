import numpy as np
import pandas as pd
from src.evaluator import evaluate, EvalResult

ACTUAL = pd.Series([100, 200, 150, 180, 220])
PREDICTED = pd.Series([110, 190, 160, 175, 210])

def test_returns_eval_result():
    result = evaluate(ACTUAL, PREDICTED)
    assert isinstance(result, EvalResult)

def test_mape_positive():
    result = evaluate(ACTUAL, PREDICTED)
    assert result.mape > 0

def test_rmse_positive():
    result = evaluate(ACTUAL, PREDICTED)
    assert result.rmse > 0

def test_mae_positive():
    result = evaluate(ACTUAL, PREDICTED)
    assert result.mae > 0

def test_perfect_forecast_zero_error():
    result = evaluate(ACTUAL, ACTUAL.copy())
    assert result.mape == 0.0
    assert result.rmse == 0.0

def test_residuals_length():
    result = evaluate(ACTUAL, PREDICTED)
    assert len(result.residuals) == len(ACTUAL)
