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
POST /predict (Pydantic-validated) → tuned logistic regression pipeline → churn probability + label
Batch path → Evidently DataDriftPreset → per-feature drift report in /reports

- API: FastAPI, `/health` and `/predict`
- Model: tuned logistic regression pipeline (imputation, scaling, one-hot encoding), artifact saved via joblib
- Validation: Pydantic request schema
- Drift: Evidently `DataDriftPreset` on input features
- Tests: Pytest (API + schema, model monkeypatched)
- CI: GitHub Actions on push/PR

## Results (IBM Telco Churn, 7k rows, held-out test set)

| Model | ROC-AUC | PR-AUC | F1 | F2 | Precision | Recall |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline, threshold 0.50) | 0.842 | 0.634 | 0.604 | 0.576 | 0.657 | 0.559 |
| Tuned Logistic Regression (threshold 0.1698) | 0.842 | 0.636 | 0.597 | 0.748 | 0.447 | 0.898 |

**Tuning:** Logistic-regression regularization (`C`, L1/L2 penalty, and class weighting)
is selected by 5-fold stratified cross-validation using average precision. The decision
threshold is selected from out-of-fold training predictions to maximize F2, favoring
recall because missed churners are costly for retention. On the untouched test split,
this raises recall from 0.559 to 0.898 while lowering precision from 0.657 to 0.447.
The selected threshold is stored with the model and used by the API.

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
