# TSLA Stock Prediction

A machine learning project to predict Tesla (TSLA) stock prices using historical data and technical indicators.

## Project Structure
- `data/`: Contains raw and processed data.
- `notebooks/`: Jupyter notebooks for EDA and experimentation.
- `src/`: Python source code for data loading, preprocessing, model training, etc.
- `models/`: Saved ML models (.pkl).
- `outputs/`: Generated graphs, metrics, and reports.
- `app/`: Flask web application for prediction.

## Workflow
1. Load Data (from Yahoo Finance or CSV)
2. Preprocessing & Feature Engineering (RSI, MA, EMA, Lag features)
3. Train Models (Linear Regression, Decision Tree, Random Forest)
4. Evaluate & Save Results

## Setup & Run
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Run pipeline:
   ```bash
   python main.py
   ```
3. Run web app:
   ```bash
   cd app
   python app.py
   ```
