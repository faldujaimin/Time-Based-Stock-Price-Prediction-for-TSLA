import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_stock_trend(df, path):
    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['Close'], label='Actual Price')
    plt.title('TSLA Stock Price Trend')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.savefig(path)
    plt.close()

def plot_correlation_heatmap(df, features, path):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[features].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.savefig(path)
    plt.close()

def plot_prediction_vs_actual(y_test, y_pred, model_name, path):
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.values, label='Actual Price', color='blue')
    plt.plot(y_pred, label=f'Predicted Price ({model_name})', color='red', linestyle='dashed')
    plt.title(f'{model_name}: Actual vs Predicted')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.savefig(path)
    plt.close()

def plot_feature_importance(importances, features, path):
    plt.figure(figsize=(10, 6))
    indices = np.argsort(importances)[::-1]
    sorted_features = np.array(features)[indices]
    
    sns.barplot(x=importances[indices], y=sorted_features, palette="viridis", hue=sorted_features)
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
