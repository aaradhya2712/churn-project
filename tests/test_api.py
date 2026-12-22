import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.5,
    "TotalCharges": 840.0
}

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_valid_prediction():
    response = client.post("/predict", json=VALID_CUSTOMER)
    assert response.status_code == 200
    result = response.json()
    assert 0 <= result["churn_probability"] <= 1
    assert result["churn_prediction"] in ["Yes", "No"]
    assert len(result["top_reasons"]) <= 3

def test_invalid_contract_is_rejected():
    customer = VALID_CUSTOMER.copy()
    customer["Contract"] = "Weekly"
    response = client.post("/predict", json=customer)
    assert response.status_code == 422

def test_missing_field_is_rejected():
    customer = VALID_CUSTOMER.copy()
    customer.pop("Contract")
    response = client.post("/predict", json=customer)
    assert response.status_code == 422

def test_negative_tenure_is_rejected():
    customer = VALID_CUSTOMER.copy()
    customer["tenure"] = -1
    response = client.post("/predict", json=customer)
    assert response.status_code == 422

def test_zero_tenure_is_accepted():
    customer = VALID_CUSTOMER.copy()
    customer["tenure"] = 0
    customer["TotalCharges"] = 0.0
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
