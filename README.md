# Churn Drift Service

## Problem
Customer churn prediction is a standard tabular ML task — but deployed churn models
silently degrade when the input distribution shifts (new pricing, new customer segments,
seasonal behavior). This project builds an end-to-end churn prediction service **with
feature-drift monitoring**, so a small team gets both predictions and an early warning
that the model's inputs have moved.

## Who it's for
A small SaaS or telecom team that wants a churn-scoring API and drift visibility without
standing up a full MLOps platform.

## Architecture
POST /predict (Pydantic-validated) → LightGBM pipeline → churn probability + label
Batch path → Evidently DataDriftPreset → per-feature drift report in /reports

- API: FastAPI, `/health` and `/predict`
- Model: LightGBM pipeline (preprocessing + classifier), artifact saved via joblib
- Validation: Pydantic request schema
- Drift: Evidently `DataDriftPreset` on input features
- Tests: Pytest (API + schema, model monkeypatched)
- CI: GitHub Actions on push/PR

## Results (IBM Telco Churn, 7k rows, held-out test set)

| Model | ROC-AUC | PR-AUC | F1@0.5 | Precision | Recall |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.842 | 0.633 | 0.604 | 0.657 | 0.559 |
| LightGBM | 0.835 | 0.644 | 0.579 | 0.644 | 0.527 |

**Model selection note:** On 7k rows the logistic baseline is competitive (higher
ROC-AUC and F1 at default threshold). LightGBM was kept for native categorical/non-linear
handling and scalability, with its decision threshold tuned via `scipy.optimize.minimize`
to favor recall (false negatives are costlier than false positives for retention).
Honest takeaway: for small tabular churn data, a tuned logistic regression is a strong
baseline — the complexity of boosting isn't automatically justified.

## What it does well / what it fails at
- Works: [e.g., stable predictions on in-distribution requests; drift report flags
  shifted features]
- Fails / limits: [e.g., cold-start customers (tenure=0); no automated retraining yet;
  drift is surfaced but not yet wired to an alert]

## How to run
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.models.train
uvicorn src.api.main:app --reload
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



## What I'd do next
- Threshold-triggered drift alerts (e.g., webhook when >30% of features drift)
- Automated retraining on drift detection
- Deploy to Render/Railway + live demo link
