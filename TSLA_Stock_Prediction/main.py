import os
from src.data_loader import fetch_data
from src.preprocessing import preprocess_data
from src.train_test_split import time_based_split
from src.linear_regression_model import train_linear_regression, predict_linear_regression
from src.decision_tree_model import train_decision_tree, predict_decision_tree
from src.random_forest_model import train_random_forest, predict_random_forest, feature_importance
from src.evaluation import evaluate_model
from src.visualization import plot_stock_trend, plot_correlation_heatmap, plot_prediction_vs_actual, plot_feature_importance
from src.utils import save_model, save_evaluation_scores

def main():
    print("Starting TSLA Stock Prediction Pipeline...")

    # Load Data
    df_raw = fetch_data()
    os.makedirs('data/raw', exist_ok=True)
    df_raw.to_csv('data/raw/TSLA.csv', index=False)
    
    # Preprocess Data
    df = preprocess_data(df_raw)
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/processed_TSLA.csv', index=False)

    features = ['Open', 'High', 'Low', 'Volume', 'Close_lag1', 'Close_lag2', 'Close_lag3', 'MA_10', 'MA_50', 'EMA_10', 'RSI']
    target = 'Close'
    
    # Visualization - Data Analysis
    os.makedirs('outputs/graphs', exist_ok=True)
    plot_stock_trend(df_raw, 'outputs/graphs/stock_trend.png')
    plot_correlation_heatmap(df, features + [target], 'outputs/graphs/correlation_heatmap.png')

    X = df[features]
    y = df[target]

    # Train/Test Split
    X_train, X_test, y_train, y_test = time_based_split(X, y, test_size=0.2)
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}\n")

    scores = []
    os.makedirs('models', exist_ok=True)

    # Linear Regression
    lr_model = train_linear_regression(X_train, y_train)
    save_model(lr_model, 'models/linear_regression.pkl')
    lr_pred = predict_linear_regression(lr_model, X_test)
    lr_score = evaluate_model(y_test, lr_pred, "Linear Regression")
    scores.append(lr_score)
    plot_prediction_vs_actual(y_test, lr_pred, "Linear Regression", 'outputs/graphs/prediction_vs_actual.png')

    # Decision Tree
    dt_model = train_decision_tree(X_train, y_train)
    save_model(dt_model, 'models/decision_tree.pkl')
    dt_pred = predict_decision_tree(dt_model, X_test)
    dt_score = evaluate_model(y_test, dt_pred, "Decision Tree Regressor")
    scores.append(dt_score)

    # Random Forest
    rf_model = train_random_forest(X_train, y_train)
    save_model(rf_model, 'models/random_forest.pkl')
    rf_pred = predict_random_forest(rf_model, X_test)
    rf_score = evaluate_model(y_test, rf_pred, "Random Forest Regressor")
    scores.append(rf_score)
    
    # Feature Importance for RF
    importances = feature_importance(rf_model)
    plot_feature_importance(importances, features, 'outputs/graphs/feature_importance.png')

    # Save metrics
    os.makedirs('outputs/metrics', exist_ok=True)
    save_evaluation_scores(scores, 'outputs/metrics/evaluation_scores.csv')

    # Generate Report
    os.makedirs('outputs/reports', exist_ok=True)
    with open('outputs/reports/model_report.txt', 'w') as f:
        f.write("Model Evaluation Report\n")
        f.write("========================\n\n")
        best_model = min(scores, key=lambda x: x['RMSE'])
        f.write(f"Best Model based on RMSE: {best_model['Model']}\n")
        f.write(f"RMSE: {best_model['RMSE']:.4f}\n")
        f.write(f"R2 Score: {best_model['R2']:.4f}\n\n")
        f.write("All Scores:\n")
        for s in scores:
            f.write(f"{s['Model']} - MAE: {s['MAE']:.4f}, RMSE: {s['RMSE']:.4f}, R2: {s['R2']:.4f}\n")

    print("Pipeline finished successfully.")

if __name__ == "__main__":
    main()
