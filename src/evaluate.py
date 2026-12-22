from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.preprocess import add_features

PROJECT_FOLDER = Path(__file__).resolve().parents[1]
df = pd.read_csv(PROJECT_FOLDER / "data" / "task2_churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", pd.NA), errors="coerce")
df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
df["Churn"] = df["Churn"].astype(str).str.strip().map({"No": 0, "Yes": 1})
df = add_features(df).dropna(subset=["Churn"])
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)
_, X_valid, _, y_valid = train_test_split(
    X_train, y_train, test_size=0.1765, stratify=y_train, random_state=42
)
model = joblib.load(PROJECT_FOLDER / "artifacts" / "churn_pipeline.joblib")
with open(PROJECT_FOLDER / "artifacts" / "threshold.json") as file:
    threshold = json.load(file)["threshold"]

probabilities = model.predict_proba(X_valid)[:, 1]
predictions = (probabilities >= threshold).astype(int)
print("Validation threshold:", round(threshold, 2))
print("Validation precision:", round(precision_score(y_valid, predictions, zero_division=0), 3))
print("Validation recall:", round(recall_score(y_valid, predictions, zero_division=0), 3))
print("Validation ROC-AUC:", round(roc_auc_score(y_valid, probabilities), 3))
print("Validation PR-AUC:", round(average_precision_score(y_valid, probabilities), 3))
print("Validation confusion matrix (stayed/churned):")
print(confusion_matrix(y_valid, predictions))
