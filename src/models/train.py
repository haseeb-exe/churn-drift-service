from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DECISION_THRESHOLD,
    PROCESSED_DIR,
    RANDOM_SEED,
)

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    numerical_cols = [col for col in X.columns if col not in categorical_cols]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )


def evaluate_model(
    name: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = DECISION_THRESHOLD,
) -> None:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)
    f1 = f1_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)

    print(
        f"[{name}] ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | "
        f"F1 (@{threshold}): {f1:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}"
    )


def train() -> None:
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze("columns")

    baseline_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
            ),
        ]
    )
    baseline_pipeline.fit(X_train, y_train)
    evaluate_model("LogisticRegression Baseline", baseline_pipeline, X_test, y_test)

    lgbm_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    random_state=RANDOM_SEED,
                    verbose=-1,
                ),
            ),
        ]
    )
    lgbm_pipeline.fit(X_train, y_train)
    evaluate_model("LightGBM", lgbm_pipeline, X_test, y_test)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "churn_model.joblib"
    joblib.dump(lgbm_pipeline, model_path)
    print(f"Saved trained LightGBM pipeline to {model_path}")


if __name__ == "__main__":
    train()