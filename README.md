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
- Model: tuned logistic regression pipeline (imputation, scaling, one-hot encoding), artifact saved via joblib to `artifacts/churn_model.joblib` (the directory is created if needed)
- Validation: Pydantic request schema
- Drift: Evidently `DataDriftPreset` on input features
- Tests: Pytest (API + schema, model monkeypatched)
- CI: GitHub Actions on push/PR

## Results (IBM Telco Churn, 7k rows, held-out test set)

| Model | Threshold | ROC-AUC | PR-AUC | F1 | F2 | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tuned Logistic Regression | 0.1698 | 0.8425 | 0.6358 | 0.5973 | 0.7477 | 0.4474 | 0.8984 |
| Tuned LightGBM | 0.1372 | 0.8314 | 0.6319 | 0.5860 | 0.7306 | 0.4407 | 0.8743 |

Both decision thresholds were selected to maximize F2 on out-of-fold predictions from
the same 5-fold stratified split, then evaluated on the same untouched test set. Logistic
regression hyperparameters (`C`, L1/L2 penalty, and class weighting) were selected by
cross-validated average precision. LightGBM used the existing 200-tree, 0.05 learning-rate
configuration; its threshold, not its hyperparameters, was tuned.

**Did LightGBM's non-linear capability beat tuned Logistic Regression? No, not on this
split.** Logistic Regression leads by 0.0111 ROC-AUC, 0.0039 PR-AUC, 0.0171 F2, and
0.0241 recall. The ranking-score gains are small; the F2 and recall gains are more
relevant to the project's recall-first goal. This is evidence for this held-out split,
not proof that logistic regression is generally superior.

## What it does well / what it fails at
## What it does well / what it fails at
- **Works:** Surfaces feature distribution shifts via Evidently that accuracy-only monitoring would miss. The API validates inputs strictly via Pydantic, and the LightGBM baseline is explicitly beaten by the tuned Logistic Regression on the primary business metric (F2).
- **Fails / limits:** Cold-start customers (tenure=0) may fall into a default probability bucket due to lack of history. Drift is evaluated on-demand via batch script, not wired into live request logging, and there is no automated retraining trigger yet.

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
