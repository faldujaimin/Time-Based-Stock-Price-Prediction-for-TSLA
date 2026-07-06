import pandas as pd
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'TSLA_Stock_Prediction')))
from src.preprocessing import preprocess_data

df = pd.DataFrame({
    'Date': ['2025-01-01', '2025-01-02', '2025-01-03', '2025-01-04', '2025-01-05'],
    'Open': [100, 101, 102, 103, 104],
    'High': [105, 106, 107, 108, 109],
    'Low': [95, 96, 97, 98, 99],
    'Close': [101, 102, 103, 104, 105],
    'Volume': [1000, 1100, 1200, 1300, 1400]
})
df['Date'] = pd.to_datetime(df['Date'])

processed_df = preprocess_data(df)
print(f"Shape: {processed_df.shape}")
print(processed_df)
