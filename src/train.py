from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocess import add_features

project_folder = Path(__file__).resolve().parents[1]
data_file = project_folder / "data" / "task2_churn.csv"
artifact_folder = project_folder / "artifacts"

data = pd.read_csv(data_file)
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"].astype(str).str.strip().replace("", pd.NA), errors="coerce")
data["MonthlyCharges"] = pd.to_numeric(data["MonthlyCharges"], errors="coerce")
data["Churn"] = data["Churn"].astype(str).str.strip().map({"No": 0, "Yes": 1})
data = add_features(data).dropna(subset=["Churn"])

X = data.drop(columns=["customerID", "Churn"])
y = data["Churn"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)
X_train, X_valid, y_train, y_valid = train_test_split(
    X_train, y_train, test_size=0.1765, stratify=y_train, random_state=42
)

number_columns = X_train.select_dtypes(include="number").columns.tolist()
text_columns = X_train.select_dtypes(exclude="number").columns.tolist()

number_processing = Pipeline([
    ("fill_missing", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])
text_processing = Pipeline([
    ("fill_missing", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore"))
])

prepare_columns = ColumnTransformer([
    ("numbers", number_processing, number_columns),
    ("text", text_processing, text_columns)
])

model = Pipeline([
    ("preprocessor", prepare_columns),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_valid)[:, 1]
thresholds = [step / 100 for step in range(1, 100)]
profits = []
for threshold in thresholds:
    contacted = probabilities >= threshold
    saved_customers = ((y_valid.to_numpy() == 1) & contacted).sum()
    contacted_customers = contacted.sum()
    profits.append(8000 * saved_customers - 500 * contacted_customers)
best_threshold = thresholds[profits.index(max(profits))]

artifact_folder.mkdir(parents=True, exist_ok=True)
joblib.dump(model, artifact_folder / "churn_pipeline.joblib")
with open(artifact_folder / "threshold.json", "w") as file:
    json.dump({"threshold": best_threshold}, file)

print("Model saved in:", artifact_folder)
print("Chosen threshold:", round(best_threshold, 2))
