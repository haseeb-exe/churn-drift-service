import numpy as np
from fastapi.testclient import TestClient

import src.api.main as main_module
from src.api.main import app

client = TestClient(app)

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 79.85,
    "TotalCharges": 958.2,
}


class DummyChurnModel:
    def predict_proba(self, X):
        return np.array([[0.35, 0.65] for _ in range(len(X))])


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_predict_valid_customer(monkeypatch):
    monkeypatch.setattr(main_module, "model", DummyChurnModel())

    response = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 200

    data = response.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert isinstance(data["will_churn"], bool)
    assert data["latency_ms"] >= 0.0


def test_predict_missing_field_returns_422():
    invalid_payload = {k: v for k, v in SAMPLE_CUSTOMER.items() if k != "tenure"}
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_predict_returns_503_when_model_missing(monkeypatch):
    monkeypatch.setattr(main_module, "model", None)

    response = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 503