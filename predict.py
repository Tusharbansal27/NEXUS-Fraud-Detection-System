import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fraud_model.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "threshold.pkl"

model = joblib.load(MODEL_PATH)
threshold = joblib.load(THRESHOLD_PATH)


def predict_fraud(transaction):
    """
    Predict whether a credit card transaction is fraudulent.

    transaction: Dictionary containing Time, V1-V28 and Amount.
    """

    required_features = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

    missing = [feature for feature in required_features
               if feature not in transaction]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    input_data = pd.DataFrame(
        [[transaction[feature] for feature in required_features]],
        columns=required_features
    )

    probability = float(model.predict_proba(input_data)[0][1])
    prediction = int(probability >= float(threshold))

    return {
        "prediction": "Fraud" if prediction else "Legitimate",
        "fraud_probability": round(probability * 100, 2),
        "threshold": float(threshold)
    }


if __name__ == "__main__":
    print("NEXUS Fraud Detection System")
    print("Import predict_fraud() and provide transaction features.")