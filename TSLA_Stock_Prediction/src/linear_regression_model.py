from sklearn.linear_model import LinearRegression
import joblib

def train_linear_regression(X_train, y_train):
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    return lr

def predict_linear_regression(model, X_test):
    return model.predict(X_test)

def save_model(model, path):
    joblib.dump(model, path)
