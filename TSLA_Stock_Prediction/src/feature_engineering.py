# src/feature_engineering.py
"""Feature engineering utilities for TSLA stock data.
All functions operate on a pandas DataFrame that already contains the required columns:
`Open`, `High`, `Low`, `Close`, `Volume`, `Date`.
"""

import pandas as pd
import numpy as np

def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all required technical indicators to the DataFrame.
    Returns a DataFrame with the original columns plus:
    - Daily_Return
    - Close_lag1, Close_lag3, Close_lag5
    - MA_10, MA_20, MA_50
    - EMA_10, EMA_20
    - RSI (14)
    - Volatility (7-day std of returns)
    - Vol_Change_Pct (day-over-day volume % change)
    """
    df = df.copy()
    # Daily return
    df['Daily_Return'] = df['Close'].pct_change()
    # Lag features
    for lag in (1, 2, 3):
        df[f'Close_lag{lag}'] = df['Close'].shift(lag)
    # Moving averages
    for window in (10, 20, 50):
        df[f'MA_{window}'] = df['Close'].rolling(window=window).mean()
    # Exponential moving averages
    for span in (10, 20):
        df[f'EMA_{span}'] = df['Close'].ewm(span=span, adjust=False).mean()
    # RSI (14)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / roll_down
    df['RSI'] = 100 - (100 / (1 + rs))
    # Volatility (std of daily returns over 7 days)
    df['Volatility'] = df['Daily_Return'].rolling(7).std()
    # Volume change percentage day-over-day
    df['Vol_Change_Pct'] = df['Volume'].pct_change()
    # Drop rows that contain NaN because of rolling/shifting
    df = df.dropna().reset_index(drop=True)
    return df
    """Add all required technical indicators to the DataFrame.

    Returns a DataFrame with the original columns plus:
    - Daily_Return
    - Close_lag1, Close_lag3, Close_lag5
    - MA_10, MA_20, MA_50
    - EMA_10, EMA_20
    - RSI (14‑period)
    - Volatility (7‑day standard deviation of returns)
    - Vol_Change_Pct (day‑over‑day volume percentage change)
    """
    df = df.copy()
    # Daily return
    df['Daily_Return'] = df['Close'].pct_change()
    # Lag features
    for lag in (1, 3, 5):
        df[f'Close_lag{lag}'] = df['Close'].shift(lag)
    # Moving averages
    for window in (10, 20, 50):
        df[f'MA_{window}'] = df['Close'].rolling(window=window).mean()
    # Exponential moving averages
    for span in (10, 20):
        df[f'EMA_{span}'] = df['Close'].ewm(span=span, adjust=False).mean()
    # RSI (14‑period)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / roll_down
    df['RSI'] = 100 - (100 / (1 + rs))
    # Volatility (7‑day std of daily returns)
    df['Volatility'] = df['Daily_Return'].rolling(7).std()
    # Volume change percentage (day‑over‑day)
    df['Vol_Change_Pct'] = df['Volume'].pct_change()
    # Drop rows introduced by rolling/shifting that contain NaN
    df = df.dropna().reset_index(drop=True)
    return df
