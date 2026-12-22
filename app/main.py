from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI

from src.preprocess import add_features
from app.schemas import CustomerInput


PROJECT_FOLDER = Path(__file__).resolve().parents[1]

model = joblib.load(
  PROJECT_FOLDER / "artifacts" / "churn_pipeline.joblib"
)

with open(PROJECT_FOLDER / "artifacts" / "threshold.json") as file:
  threshold = json.load(file)["threshold"]

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]
feature_names = preprocessor.get_feature_names_out()

app = FastAPI(title="Customer Churn Prediction API")


@app.get("/health")
def health():
  return {"status": "ok"}


@app.post("/predict")
def predict(customer: CustomerInput):
  row = pd.DataFrame([customer.model_dump()])
  row = add_features(row)

  probability = float(model.predict_proba(row)[0, 1])
  predicted_label = "Yes" if probability >= threshold else "No"
  transformed_row = preprocessor.transform(row)
  if hasattr(transformed_row, "toarray"):
      transformed_row = transformed_row.toarray()

  contributions = transformed_row[0] * classifier.coef_[0]
  top_indices = np.argsort(np.abs(contributions))[::-1][:3]

  reasons = []
  for index in top_indices:
      direction = (
          "raises churn risk"
          if contributions[index] > 0
          else "lowers churn risk"
      )
      reasons.append({
          "feature": str(feature_names[index]),
          "direction": direction
      })

  return {
      "churn_probability": round(probability, 4),
      "churn_prediction": predicted_label,
      "threshold": round(threshold, 4),
      "top_reasons": reasons
  }
