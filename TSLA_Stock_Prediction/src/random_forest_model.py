from sklearn.ensemble import RandomForestRegressor

def train_random_forest(X_train, y_train):
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    return rf

def predict_random_forest(model, X_test):
    return model.predict(X_test)

def feature_importance(rf_model):
    return rf_model.feature_importances_
