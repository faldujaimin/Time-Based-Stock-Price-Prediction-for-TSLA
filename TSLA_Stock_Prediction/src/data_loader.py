import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

REQUIRED_COLS = {"Open", "High", "Low", "Close", "Volume", "Date"}

def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV file containing historical stock data.
    - Handles alternative column names (e.g., "Adj Close" → "Close").
    - Validates required OHLC columns.
    - Parses dates, sorts chronologically, coerces numeric types.
    Returns a clean DataFrame or raises a descriptive ValueError.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path)
    # Normalise column names (strip whitespace)
    df.columns = [c.strip() for c in df.columns]

    # Map common alternative names to the canonical ones
    alt_mapping = {
        'Adj Close': 'Close',
        'Adj_Close': 'Close',
        'Close Price': 'Close',
        'Close_Price': 'Close',
        'Open Price': 'Open',
        'Open_Price': 'Open',
        'High Price': 'High',
        'High_Price': 'High',
        'Low Price': 'Low',
        'Low_Price': 'Low',
        'Volume Traded': 'Volume',
        'Volume_Traded': 'Volume',
        'Date': 'Date',
        'Datetime': 'Date',
        'Timestamp': 'Date'
    }
    df.rename(columns=lambda col: alt_mapping.get(col, col), inplace=True)

    # Required columns after mapping
    required = {"Open", "High", "Low", "Close", "Volume", "Date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Uploaded CSV is missing required columns: {', '.join(sorted(missing))}. "
            "Please ensure the file contains Open, High, Low, Close, Volume, and Date columns (or their common equivalents)."
        )

    # Parse dates
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date'])

    # Convert numeric columns
    numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=numeric_cols)

    df = df.sort_values('Date').reset_index(drop=True)
    logger.info(f"Loaded CSV {path.name}: {len(df)} rows")
    return df
