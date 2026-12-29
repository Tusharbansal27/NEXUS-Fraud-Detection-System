import pandas as pd
import os
import time
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "threshold.pkl")

RF_MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest_model.pkl")
RF_THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "random_forest_threshold.pkl")

RESULT_PATH = os.path.join(BASE_DIR, "models", "model_comparison.csv")

# =====================================
# 2. LOAD DATASET
# =====================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates()

X = df.drop("Class", axis=1)
y = df["Class"]

print("Dataset shape:", X.shape)
print("Fraud transactions:", int(y.sum()))

# =====================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# =====================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

# =====================================
# 4. PREPROCESSING
# =====================================

def create_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), ["Time", "Amount"])
        ],
        remainder="passthrough"
    )

# =====================================
# 5. THRESHOLD TUNING
# =====================================

def find_best_threshold(model, X_validation, y_validation):

    probabilities = model.predict_proba(X_validation)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_validation, probabilities
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = f1_scores.argmax()

    return (
        float(thresholds[best_index]),
        float(precision[best_index]),
        float(recall[best_index]),
        float(f1_scores[best_index])
    )

# =====================================
# 6. MODEL DEFINITIONS
# =====================================

models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])
}

# =====================================
# 7. TRAIN AND EVALUATE MODELS
# =====================================

results = []

for name, model in models.items():

    print("\n" + "=" * 45)
    print("Training:", name)

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print("Training completed in:", round(training_time, 2), "seconds")

    # Validation threshold
    threshold, val_precision, val_recall, val_f1 = (
        find_best_threshold(model, X_val, y_val)
    )

    # Test evaluation
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(y_test, test_predictions)
    precision = precision_score(
        y_test, test_predictions, zero_division=0
    )
    recall = recall_score(
        y_test, test_predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, test_predictions, zero_division=0
    )

    cm = confusion_matrix(y_test, test_predictions)

    print("\nSelected Threshold:", threshold)
    print("Test Accuracy:", round(accuracy, 4))
    print("Test Precision:", round(precision, 4))
    print("Test Recall:", round(recall, 4))
    print("Test F1 Score:", round(f1, 4))
    print("Confusion Matrix:\n", cm)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Training Time (seconds)": training_time,
        "Threshold": threshold
    })

    # Keep Logistic Regression as primary SHAP model
    if name == "Logistic Regression":

        joblib.dump(model, MODEL_PATH)
        joblib.dump(threshold, THRESHOLD_PATH)

    # Save Random Forest separately
    elif name == "Random Forest":

        joblib.dump(model, RF_MODEL_PATH)
        joblib.dump(threshold, RF_THRESHOLD_PATH)

# =====================================
# 8. SAVE MODEL COMPARISON
# =====================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="F1 Score",
    ascending=False
)

comparison.to_csv(RESULT_PATH, index=False)

print("\n" + "=" * 45)
print("FINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nAll models saved successfully!")
print("Logistic Regression remains the primary SHAP model.")
print("Random Forest saved separately.")
print("Comparison saved to:", RESULT_PATH)
print("\nTRAINING COMPLETED!")