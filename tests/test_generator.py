import pandas as pd
from src.generator import generate_transactions

def test_returns_dataframe():
    df = generate_transactions()
    assert isinstance(df, pd.DataFrame)

def test_columns():
    df = generate_transactions()
    assert "ds" in df.columns and "y" in df.columns

def test_row_count_2_years():
    df = generate_transactions()
    assert len(df) == 730

def test_ds_is_datetime():
    df = generate_transactions()
    assert pd.api.types.is_datetime64_any_dtype(df["ds"])

def test_no_nulls():
    df = generate_transactions()
    assert df.isnull().sum().sum() == 0

def test_values_positive():
    df = generate_transactions()
    assert (df["y"] > 0).all()

def test_reproducible():
    df1 = generate_transactions(seed=42)
    df2 = generate_transactions(seed=42)
    assert df1["y"].equals(df2["y"])

def test_weekend_lower_than_weekday():
    df = generate_transactions(seed=42)
    df["dow"] = df["ds"].dt.dayofweek
    weekday_mean = df[df["dow"] < 5]["y"].mean()
    weekend_mean = df[df["dow"] >= 5]["y"].mean()
    assert weekday_mean > weekend_mean
