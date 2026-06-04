import pandas as pd
import numpy as np
from src.generator import generate_transactions
from src.preprocessor import preprocess, flag_outliers

def test_preprocess_no_nulls():
    df = generate_transactions()
    result = preprocess(df)
    assert result.isnull().sum().sum() == 0

def test_preprocess_fills_gaps():
    df = generate_transactions().iloc[[0, 1, 3, 4]].reset_index(drop=True)  # skip day 2
    result = preprocess(df)
    assert len(result) >= 4

def test_preprocess_returns_sorted():
    df = generate_transactions().sample(frac=1, random_state=1)
    result = preprocess(df)
    assert result["ds"].is_monotonic_increasing

def test_flag_outliers_returns_series():
    df = generate_transactions()
    flags = flag_outliers(df)
    assert len(flags) == len(df)
    assert flags.dtype == bool

def test_flag_outliers_injects_detected():
    df = generate_transactions().copy()
    df.loc[100, "y"] = int(df["y"].mean() * 10)  # inject obvious outlier
    flags = flag_outliers(df)
    assert flags.iloc[100]
