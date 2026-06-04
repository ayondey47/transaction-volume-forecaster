# Transaction Volume Forecaster

Forecast daily transaction volumes with Facebook Prophet (statsmodels ARIMA fallback), trend/seasonality decomposition, and holdout evaluation.

## Features
- Synthetic 2-year dataset with trend, weekly/monthly seasonality, US holidays, and noise
- Outlier detection (3σ rolling window)
- Prophet with US holiday effects; automatic ARIMA fallback if Prophet unavailable
- MAPE, RMSE, MAE on holdout window
- Confidence interval visualization
- Trend + seasonality component decomposition

## Setup
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests
```bash
pytest tests/ -v
```
