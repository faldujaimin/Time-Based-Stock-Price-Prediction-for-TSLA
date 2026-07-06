import joblib
import pandas as pd

def save_model(model, path):
    joblib.dump(model, path)
    print(f"Model saved to {path}")

def save_evaluation_scores(scores, path):
    df = pd.DataFrame(scores)
    df.to_csv(path, index=False)
    print(f"Scores saved to {path}")
