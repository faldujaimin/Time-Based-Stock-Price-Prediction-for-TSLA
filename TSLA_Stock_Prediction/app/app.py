# 	python -m streamlit run app/app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
import datetime
import yfinance as yf
import logging
import json
from pathlib import Path

# Ensure src modules can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_csv
from src.feature_engineering import add_technical_features

# Configure logger
LOG_FILE = Path(__file__).parent.parent / "logs" / "app.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Simple user store (JSON file)
USERS_FILE = Path(__file__).parent.parent / "users.json"

def load_users():
    if USERS_FILE.is_file():
        try:
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load users: {e}")
    return {}

def save_users(users):
    try:
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(users, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to save users: {e}")

def authenticate(username, password):
    users = load_users()
    return users.get(username) == password

def register_user(username, password):
    users = load_users()
    if username in users:
        return False, "Username already exists"
    users[username] = password
    save_users(users)
    return True, "User registered successfully"


# Helper function to fetch and cache stock data
@st.cache_data(show_spinner=False)
def fetch_data(ticker, period="1y"):
    """Fetch historical stock data with simple in‑memory caching."""
    df = yf.download(ticker, period=period)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df.reset_index(inplace=True)
    df['ticker_name'] = ticker
    return df

# Load models
models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
loaded_models = {}
model_files = {
    'random_forest.pkl': 'Random Forest Regressor',
    'linear_regression.pkl': 'Linear Regression',
    'decision_tree.pkl': 'Decision Tree Regressor'
}
for file_name, display_name in model_files.items():
    path = os.path.join(models_dir, file_name)
    if os.path.exists(path):
        loaded_models[file_name] = joblib.load(path)

# Load evaluation metrics
metrics_path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'metrics', 'evaluation_scores.csv')
model_metrics = []
if os.path.exists(metrics_path):
    try:
        metrics_df = pd.read_csv(metrics_path)
        model_metrics = metrics_df.to_dict(orient='records')
    except Exception as e:
        print(f"Error loading metrics: {e}")

def get_technical_signals(row):
    """Generate technical BUY/SELL/NEUTRAL signals based on indicator values."""
    signals = []
    # RSI Signals
    rsi = row['RSI']
    if rsi < 30:
        rsi_sig = {'indicator': 'RSI (14)', 'val': f"{rsi:.2f}", 'status': 'Oversold', 'action': 'Strong BUY', 'class': 'success'}
    elif rsi > 70:
        rsi_sig = {'indicator': 'RSI (14)', 'val': f"{rsi:.2f}", 'status': 'Overbought', 'action': 'Strong SELL', 'class': 'danger'}
    else:
        rsi_sig = {'indicator': 'RSI (14)', 'val': f"{rsi:.2f}", 'status': 'Neutral', 'action': 'NEUTRAL', 'class': 'secondary'}
    signals.append(rsi_sig)
    # MA 10 Crossover
    close = row['Close']
    ma10 = row['MA_10']
    if close > ma10:
        ma10_sig = {'indicator': 'MA (10)', 'val': f"${ma10:.2f}", 'status': 'Price Above MA', 'action': 'BUY', 'class': 'success'}
    else:
        ma10_sig = {'indicator': 'MA (10)', 'val': f"${ma10:.2f}", 'status': 'Price Below MA', 'action': 'SELL', 'class': 'danger'}
    signals.append(ma10_sig)
    # MA 50 Crossover
    ma50 = row['MA_50']
    if close > ma50:
        ma50_sig = {'indicator': 'MA (50)', 'val': f"${ma50:.2f}", 'status': 'Price Above MA', 'action': 'BUY', 'class': 'success'}
    else:
        ma50_sig = {'indicator': 'MA (50)', 'val': f"${ma50:.2f}", 'status': 'Price Below MA', 'action': 'SELL', 'class': 'danger'}
    signals.append(ma50_sig)
    # EMA 10 Crossover
    ema10 = row['EMA_10']
    if close > ema10:
        ema10_sig = {'indicator': 'EMA (10)', 'val': f"${ema10:.2f}", 'status': 'Price Above EMA', 'action': 'BUY', 'class': 'success'}
    else:
        ema10_sig = {'indicator': 'EMA (10)', 'val': f"${ema10:.2f}", 'status': 'Price Below EMA', 'action': 'SELL', 'class': 'danger'}
    signals.append(ema10_sig)
    # Overall AI Recommendation
    buy_count = sum(1 for s in signals if 'BUY' in s['action'])
    sell_count = sum(1 for s in signals if 'SELL' in s['action'])
    if buy_count >= 3:
        overall = {'action': 'STRONG BUY', 'class': 'success', 'desc': 'Technical indicators show robust bullish momentum. Highly favorable for buying.'}
    elif buy_count == 2:
        overall = {'action': 'BUY', 'class': 'success', 'desc': 'Technical indicators are lean bullish. Consider entry with proper risk management.'}
    elif sell_count >= 3:
        overall = {'action': 'STRONG SELL', 'class': 'danger', 'desc': 'Technical indicators show sharp bearish trends. Consider liquidating or shorting.'}
    elif sell_count == 2:
        overall = {'action': 'SELL', 'class': 'danger', 'desc': 'Indicators are turning bearish. Exercise caution.'}
    else:
        overall = {'action': 'HOLD / NEUTRAL', 'class': 'warning', 'desc': 'Indecisive market trend. Indicators are conflicting or strictly neutral.'}
    return signals, overall

def generate_forecast(df_history, model, steps=7):
    """Perform multi-step recursive forecasting."""
    df = df_history.copy()
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
    forecast_results = []
    for i in range(steps):
        last_row = df.iloc[-1]
        next_date = last_row['Date'] + pd.Timedelta(days=1)
        while next_date.weekday() >= 5:
            next_date += pd.Timedelta(days=1)
        next_row = {
            'Date': next_date,
            'Open': float(last_row['Close']),
            'High': float(last_row['Close'] * 1.015),
            'Low': float(last_row['Close'] * 0.985),
            'Close': float(last_row['Close']),
            'Volume': float(df['Volume'].tail(14).mean())
        }
        df = pd.concat([df, pd.DataFrame([next_row])], ignore_index=True)
        df_processed = add_technical_features(df)
        features = ['Open', 'High', 'Low', 'Volume', 'Close_lag1', 'Close_lag2', 'Close_lag3', 'MA_10', 'MA_50', 'EMA_10', 'RSI']
        X = df_processed[features].iloc[-1:]
        pred_close = float(model.predict(X)[0])
        df.loc[df.index[-1], 'Close'] = pred_close
        forecast_results.append({'date': next_date.strftime('%Y-%m-%d'), 'predicted_close': round(pred_close, 2)})
    return forecast_results

def process_and_predict(df, selected_model_name):
    # Strip whitespace from column names (uploaded CSVs bypass load_csv)
    df.columns = df.columns.str.strip()

    # Case-insensitive column name normalisation
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl == 'open': col_map[c] = 'Open'
        elif cl == 'high': col_map[c] = 'High'
        elif cl == 'low': col_map[c] = 'Low'
        elif cl in ('close', 'adj close', 'adj_close', 'close price', 'close_price'): col_map[c] = 'Close'
        elif cl in ('volume', 'shares traded', 'total traded quantity', 'total_traded_quantity', 'volume traded', 'volume_traded'): col_map[c] = 'Volume'
        elif cl in ('date', 'datetime', 'timestamp'): col_map[c] = 'Date'
    df.rename(columns=col_map, inplace=True)

    if 'Volume' not in df.columns:
        df['Volume'] = 0
    # Verify required OHLC columns are present
    required_cols = ['Open', 'High', 'Low', 'Close']
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        return {"error": f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}. Found columns: {list(df.columns)}"}

    # Ensure numeric types
    for col in required_cols + ['Volume']:
        if col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.replace(',', '')
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows where any required column is NaN
    df.dropna(subset=required_cols, inplace=True)
    date_col = None
    for c in df.columns:
        if c.strip().lower() == 'date':
            date_col = c
            break
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df.rename(columns={date_col: 'Date'}, inplace=True)
        df = df.sort_values('Date').reset_index(drop=True)
    else:
        df['Date'] = pd.date_range(end=datetime.date.today(), periods=len(df), freq='B')
    if len(df) < 55:
        return {"error": f"Dataset is too small (Only {len(df)} rows). At least 55 rows are needed."}
    try:
        processed_df = add_technical_features(df)
    except Exception as e:
        return {"error": f"Error during feature engineering: {str(e)}"}
    if len(processed_df) == 0:
        return {"error": "All rows were discarded during preprocessing."}
    features = ['Open', 'High', 'Low', 'Volume', 'Close_lag1', 'Close_lag2', 'Close_lag3', 'MA_10', 'MA_50', 'EMA_10', 'RSI']
    predictions = {}
    for fname, model_obj in loaded_models.items():
        try:
            X_last = processed_df[features].iloc[-1:]
            pred = float(model_obj.predict(X_last)[0])
            predictions[model_files[fname]] = round(pred, 2)
        except Exception as e:
            predictions[model_files[fname]] = f"Prediction Error: {str(e)}"
    primary_model_display = model_files.get(selected_model_name, "Random Forest Regressor")
    primary_pred = predictions.get(primary_model_display)
    latest_row = processed_df.iloc[-1]
    signals, overall_rec = get_technical_signals(latest_row)
    model = loaded_models.get(selected_model_name)
    forecast = []
    if model:
        try:
            forecast = generate_forecast(df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']], model, steps=7)
        except Exception:
            pass
    chart_history = []
    recent_df = processed_df.tail(30)
    for idx, row in recent_df.iterrows():
        chart_history.append({
            'date': row['Date'].strftime('%Y-%m-%d') if isinstance(row['Date'], pd.Timestamp) else str(row['Date']),
            'close': round(float(row['Close']), 2),
            'rsi': round(float(row['RSI']), 2),
            'ma10': round(float(row['MA_10']), 2),
            'ma50': round(float(row['MA_50']), 2)
        })
    return {
        "ticker_name": getattr(df, 'ticker_name', 'Custom CSV Upload'),
        "latest_close": round(float(latest_row['Close']), 2),
        "latest_date": latest_row['Date'].strftime('%Y-%m-%d') if isinstance(latest_row['Date'], pd.Timestamp) else str(latest_row['Date']),
        "primary_prediction": primary_pred,
        "primary_model_name": primary_model_display,
        "all_predictions": predictions,
        "signals": signals,
        "overall_rec": overall_rec,
        "forecast": forecast,
        "history": chart_history
    }

def main():
    # Initialize session state for authentication
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "username" not in st.session_state:
        st.session_state["username"] = ""

    # Authentication UI
    if not st.session_state["authenticated"]:
        st.title("TSLA Stock Prediction - Login")
        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])
        with tab_login:
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pass")
            if st.button("Login"):
                if authenticate(username, password):
                    st.session_state["authenticated"] = True
                    st.session_state["username"] = username
                    logger.info(f"User '{username}' logged in successfully.")
                    st.success("Logged in!")
                else:
                    logger.warning(f"Failed login attempt for user '{username}'.")
                    st.error("Invalid credentials.")
        with tab_signup:
            new_user = st.text_input("Choose a username", key="signup_user")
            new_pass = st.text_input("Choose a password", type="password", key="signup_pass")
            if st.button("Sign Up"):
                success, msg = register_user(new_user, new_pass)
                if success:
                    st.success(msg + " You can now log in.")
                    logger.info(f"New user registered: {new_user}")
                else:
                    st.error(msg)
        return  # Stop execution until authenticated

    # User is authenticated – show the dashboard
    st.title(f"TSLA Stock Prediction Dashboard (User: {st.session_state['username']})")
    st.sidebar.header("Settings")
    model_key = st.sidebar.selectbox("Select Model", list(model_files.keys()), format_func=lambda k: model_files[k])
    ticker_input = st.sidebar.text_input("Ticker Symbol", "TSLA")
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if st.sidebar.button("Run"):
        logger.info(f"User '{st.session_state['username']}' triggered Run with model {model_key} and ticker {ticker_input}.")
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            df.ticker_name = f"Uploaded CSV ({uploaded_file.name})"
            res = process_and_predict(df, model_key)
        else:
            df = fetch_data(ticker_input.upper())
            res = process_and_predict(df, model_key)
        if "error" in res:
            st.error(res["error"])
        else:
            st.subheader(res["ticker_name"])
            st.metric("Latest Close", res["latest_close"], delta=None)
            st.write("**Latest Date:**", res["latest_date"])
            st.write(f"**Primary Prediction ({res['primary_model_name']})**: {res['primary_prediction']}")
            st.write("**All Model Predictions**")
            st.table(pd.DataFrame.from_dict(res["all_predictions"], orient='index', columns=['Prediction']))
            st.write("**Technical Signals**")
            for sig in res["signals"]:
                st.write(f"{sig['indicator']}: {sig['val']} ({sig['status']}) - {sig['action']}")
            st.write("**Overall Recommendation**")
            st.write(f"{res['overall_rec']['action']} - {res['overall_rec']['desc']}")
            st.write("**7-Day Forecast**")
            st.table(pd.DataFrame(res["forecast"]))
            st.write("**Historical Chart (last 30 days)**")
            hist_df = pd.DataFrame(res["history"]).set_index('date')
            st.line_chart(hist_df)
            csv = pd.DataFrame(res["forecast"]).to_csv(index=False).encode()
            st.download_button(label="Download Forecast CSV", data=csv, file_name="forecast.csv", mime="text/csv")
    st.subheader("Model Evaluation Metrics")
    if model_metrics:
        st.table(pd.DataFrame(model_metrics))
    else:
        st.write("No metrics available.")

if __name__ == "__main__":
    main()







