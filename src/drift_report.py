from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from evidently import Report
from evidently.presets import DataDriftPreset

from src.preprocess import add_features

PROJECT_FOLDER = Path(__file__).resolve().parents[1]
data = pd.read_csv(PROJECT_FOLDER / "data" / "task2_churn.csv")

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"].astype(str).str.strip().replace("", pd.NA),
    errors="coerce",
)
data["MonthlyCharges"] = pd.to_numeric(data["MonthlyCharges"], errors="coerce")
data["Churn"] = data["Churn"].astype(str).str.strip().map({"No": 0, "Yes": 1})
data = add_features(data).dropna(subset=["Churn"])

X = data.drop(columns=["customerID", "Churn"])
y = data["Churn"].astype(int)

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)
X_train, _, _, _ = train_test_split(
    X_train, y_train, test_size=0.1765, stratify=y_train, random_state=42
)

reference = X_train.sample(
    n=min(1000, len(X_train)), random_state=42
).reset_index(drop=True)

current = reference.copy()
current["MonthlyCharges"] = current["MonthlyCharges"] * 1.25 + 5
current.loc[current.index[: len(current) // 2], "Contract"] = "Month-to-month"

report = Report([DataDriftPreset()])
snapshot = report.run(current_data=current, reference_data=reference)

report_folder = PROJECT_FOLDER / "reports"
report_folder.mkdir(exist_ok=True)
report_path = report_folder / "data_drift_report.html"
snapshot.save_html(str(report_path))

print(f"Drift report saved to: {report_path}")