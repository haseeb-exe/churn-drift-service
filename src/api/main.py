import time
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from typing import Any

from src.config import ARTIFACTS_DIR, DECISION_THRESHOLD

MODEL_PATH: Path = ARTIFACTS_DIR / "churn_model.joblib"


def load_model(model_path: Path = MODEL_PATH) -> Any | None:
    if not model_path.exists():
        return None
    return joblib.load(model_path)


model: Any | None = load_model()

app = FastAPI(
    title="Telco Churn Prediction API",
    description="Serves churn probability predictions using a tuned logistic regression pipeline.",
    version="0.1.0",
)


class CustomerFeatures(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class PredictionResponse(BaseModel):
    churn_probability: float
    will_churn: bool
    threshold_used: float
    latency_ms: float

try:
    model = load_model()
except FileNotFoundError:
    model = None

@app.get("/")
def root() -> dict[str, str]:
    return {"service": "Telco Churn Prediction API", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health_check() -> dict[str, str]:
    if model is None:
        return {"status": "degraded", "detail": "Model artifact missing"}
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerFeatures) -> PredictionResponse:
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python -m src.models.train` first.",
        )

    start_time = time.perf_counter()
    input_df = pd.DataFrame([customer.model_dump()])
    churn_prob = float(model.predict_proba(input_df)[0, 1])
    threshold = float(getattr(model, "decision_threshold", DECISION_THRESHOLD))
    latency_ms = (time.perf_counter() - start_time) * 1000

    return PredictionResponse(
        churn_probability=round(churn_prob, 4),
        will_churn=churn_prob >= threshold,
        threshold_used=threshold,
        latency_ms=round(latency_ms, 2),
    )
