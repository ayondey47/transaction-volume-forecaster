from dataclasses import dataclass
import pandas as pd
import numpy as np


@dataclass
class ForecastResult:
    forecast_df: pd.DataFrame
    components_df: pd.DataFrame
    model_name: str
    model: object


def _fit_prophet(df: pd.DataFrame, horizon: int) -> ForecastResult:
    from prophet import Prophet
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
    )
    try:
        m.add_country_holidays(country_name="US")
    except Exception:
        pass
    m.fit(df[["ds", "y"]])
    future = m.make_future_dataframe(periods=horizon)
    forecast = m.predict(future)
    tail = forecast.tail(horizon)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    tail["yhat"] = tail["yhat"].clip(min=0).round()
    components = forecast[["ds", "trend"]].copy()
    if "weekly" in forecast.columns:
        components["weekly"] = forecast["weekly"]
    return ForecastResult(forecast_df=tail.reset_index(drop=True),
                          components_df=components, model_name="Prophet", model=m)


def _fit_arima(df: pd.DataFrame, horizon: int) -> ForecastResult:
    from statsmodels.tsa.arima.model import ARIMA
    model = ARIMA(df["y"].values, order=(2, 1, 2))
    fit = model.fit()
    pred = fit.forecast(steps=horizon)
    last_date = df["ds"].iloc[-1]
    dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    forecast_df = pd.DataFrame({
        "ds": dates,
        "yhat": np.maximum(pred, 0).round(),
    })
    return ForecastResult(
        forecast_df=forecast_df,
        components_df=pd.DataFrame({"ds": df["ds"], "trend": df["y"].rolling(7).mean()}),
        model_name="ARIMA(2,1,2)", model=fit,
    )


def fit_forecast(df: pd.DataFrame, horizon: int = 30) -> ForecastResult:
    try:
        return _fit_prophet(df, horizon)
    except ImportError:
        return _fit_arima(df, horizon)
