# Churn Drift Service

An end-to-end customer churn prediction service built with **FastAPI**, **LightGBM**, and **Evidently AI**, backed by **Pydantic** request validation, **Pytest** API tests, and a **GitHub Actions** CI pipeline.

## Project Structure

```text
c-d-s/
├── .github/
│   └── workflows/
│       └── ci.yml          # Automated test runner on pushes and pull requests
├── artifacts/
│   └── churn_model.joblib  # Trained model artifact (gitignored; generated locally)
├── data/
│   ├── raw/                # Raw input datasets (gitignored)
│   └── processed/          # Preprocessed datasets (gitignored)
├── reports/                # Generated Evidently drift reports (gitignored)
├── src/
│   ├── api/
│   │   └── main.py         # FastAPI app, /health and /predict endpoints
│   ├── models/
│   │   └── train.py        # Model training pipeline
│   ├── monitoring/         # Drift evaluation logic with Evidently AI
│   └── config.py           # Shared paths and decision threshold configuration
├── tests/
│   └── test_api.py         # Endpoint and schema tests with monkeypatched model
└── requirements.txt

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

python -m src.models.train

uvicorn src.api.main:app --reload

Example request payload:
{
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
  "TotalCharges": 958.2
}

python -m pytest -v