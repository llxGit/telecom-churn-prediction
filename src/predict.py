from pathlib import Path

import joblib

from src.data_loader import load_data


MODEL_PATH = Path('models/best_model.joblib')

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f'model not found. Run: python -m evaluate.py'
    )

model = joblib.load(MODEL_PATH)

X, _ = load_data()

customers = X.head(5)

predictions = model.predict(customers)
probabilities = model.predict_proba(customers)[:, 1]

results = customers.copy()

results["Predicted_Churn"] = predictions
results["Churn_Probability"] = probabilities.round(4)

print("\nCUSTOMER PREDICTIONS")

print(
    results[
        ["Predicted_Churn", "Churn_Probability"]
    ].to_string(index=True)
)