import numpy as np
from fastapi.testclient import TestClient

import src.api.main as main_module
from src.api.main import app

client = TestClient(app)


class DummyPipeline:
    decision_threshold = 0.8

    def predict_proba(self, df):
        return np.array([[0.25, 0.75] for _ in range(len(df))])


def test_predict_valid_customer(monkeypatch):
    monkeypatch.setattr(main_module, "model", DummyPipeline())  # <-- paste here

    payload = {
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

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["will_churn"] is False
    assert response.json()["threshold_used"] == 0.8