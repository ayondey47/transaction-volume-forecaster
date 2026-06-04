import numpy as np
import pandas as pd
from datetime import date, timedelta


_US_HOLIDAYS = {
    (1, 1), (7, 4), (11, 11), (12, 25), (12, 26),
    (1, 15), (2, 19), (5, 27), (9, 2), (11, 28),
}


def _is_holiday(d: date) -> bool:
    return (d.month, d.day) in _US_HOLIDAYS


def generate_transactions(
    start: str = "2023-01-01",
    days: int = 730,
    base: float = 10_000,
    growth: float = 5_000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = [pd.Timestamp(start) + pd.Timedelta(days=i) for i in range(days)]

    trend = np.linspace(base, base + growth, days)

    weekly = np.array([1.18, 1.15, 1.10, 1.08, 1.12, 0.72, 0.65])
    weekly_factor = np.array([weekly[d.weekday()] for d in dates])

    def monthly_factor(d: pd.Timestamp) -> float:
        if d.month < 12:
            days_in_month = (d.replace(month=d.month + 1, day=1) - pd.Timedelta(days=1)).day
        else:
            days_in_month = 31
        day = d.day
        if day >= days_in_month - 2:
            return 1.22
        if 12 <= day <= 16:
            return 0.95
        return 1.0

    monthly_f = np.array([monthly_factor(d) for d in dates])
    holiday_f = np.array([0.60 if _is_holiday(d.date()) else 1.0 for d in dates])

    values = trend * weekly_factor * monthly_f * holiday_f
    noise = rng.normal(1.0, 0.05, days)
    values = (values * noise).clip(min=1).round().astype(int)

    return pd.DataFrame({"ds": dates, "y": values})
