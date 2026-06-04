import pandas as pd
import numpy as np


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds").reset_index(drop=True)
    full_range = pd.date_range(df["ds"].min(), df["ds"].max(), freq="D")
    df = df.set_index("ds").reindex(full_range).rename_axis("ds").reset_index()
    df["y"] = df["y"].interpolate(method="linear").round()
    df["y"] = df["y"].fillna(df["y"].median())
    return df


def flag_outliers(df: pd.DataFrame, window: int = 30, sigma: float = 3.0) -> pd.Series:
    rolling_mean = df["y"].rolling(window=window, center=True, min_periods=5).mean()
    rolling_std = df["y"].rolling(window=window, center=True, min_periods=5).std()
    rolling_std = rolling_std.fillna(rolling_std.median())
    return ((df["y"] - rolling_mean).abs() > sigma * rolling_std).fillna(False)
