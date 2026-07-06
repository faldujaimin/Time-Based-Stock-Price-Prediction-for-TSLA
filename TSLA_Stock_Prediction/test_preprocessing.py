import pandas as pd
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'TSLA_Stock_Prediction')))
from src.preprocessing import preprocess_data

df = pd.read_csv('NIFTY 50-20-05-2025-to-20-05-2026.csv')
df.columns = df.columns.str.strip()
df.rename(columns={
    'Close Price': 'Close',
    'Shares Traded': 'Volume',
    'Total Traded Quantity': 'Volume'
}, inplace=True)

if 'Volume' not in df.columns:
    df['Volume'] = 0

print(f"Before preprocessing: {df.shape}")
processed_df = preprocess_data(df)
print(f"After preprocessing: {processed_df.shape}")

