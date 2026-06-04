import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class EvalResult:
    mape: float
    rmse: float
    mae: float
    residuals: pd.Series


def evaluate(actual: pd.Series, predicted: pd.Series) -> EvalResult:
    actual = actual.reset_index(drop=True).astype(float)
    predicted = predicted.reset_index(drop=True).astype(float)
    residuals = actual - predicted
    mape_vals = np.abs(residuals / actual.replace(0, np.nan))
    mape = float(mape_vals.fillna(0).mean() * 100)
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    return EvalResult(
        mape=round(mape, 4),
        rmse=round(rmse, 4),
        mae=round(mae, 4),
        residuals=residuals,
    )
