from sklearn.preprocessing import MinMaxScaler
from src.feature_engineering import create_lag_features, calculate_rsi, calculate_moving_average, calculate_ema

def clean_data(df):
    return handle_missing_values(df)

def handle_missing_values(df):
    # Instead of dropping immediately, use backfill and forward fill
    # This allows small datasets (like 1 week of data) to not become completely empty
    df = df.bfill()
    df = df.ffill()
    
    # For technical indicators that might be completely NaN in very small datasets:
    if 'RSI' in df.columns:
        df['RSI'] = df['RSI'].fillna(50)
    
    for col in df.columns:
        if 'MA_' in col or 'EMA_' in col or 'lag' in col:
            df[col] = df[col].fillna(df['Close'])
            
    features = [col for col in df.columns if col not in ('Date', 'Date ')]
    df.dropna(subset=features, inplace=True)
    return df

def normalize_data(df, columns):
    scaler = MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])
    return df, scaler

def preprocess_data(data):
    print("Preprocessing data and creating features...")
    df = data.copy()
    
    df = create_lag_features(df)
    df = calculate_moving_average(df)
    df = calculate_ema(df)
    df['RSI'] = calculate_rsi(df)
    
    df = clean_data(df)
    return df
