from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV

def train_decision_tree(X_train, y_train):
    dt = DecisionTreeRegressor(random_state=42)
    dt.fit(X_train, y_train)
    return dt

def tune_decision_tree(X_train, y_train):
    param_grid = {
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10]
    }
    dt = DecisionTreeRegressor(random_state=42)
    grid_search = GridSearchCV(dt, param_grid, cv=3, scoring='neg_mean_squared_error')
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_

def predict_decision_tree(model, X_test):
    return model.predict(X_test)
