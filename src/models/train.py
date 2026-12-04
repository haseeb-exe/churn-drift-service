import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    DECISION_THRESHOLD,
    PROCESSED_DIR,
    RANDOM_SEED,
)
from src.models.predictor import ChurnModel


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    numerical_cols = [col for col in X.columns if col not in categorical_cols]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numerical_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )


def select_f2_threshold(
    y_true: pd.Series, probabilities: np.ndarray
) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    denominator = 4 * precision[:-1] + recall[:-1]
    f2_scores = np.divide(
        5 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    best_index = int(np.argmax(f2_scores))
    return float(thresholds[best_index]), float(f2_scores[best_index])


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
    f2 = fbeta_score(y_test, predictions, beta=2)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)

    print(
        f"[{name}] ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | "
        f"F1 (@{threshold:.4f}): {f1:.4f} | F2: {f2:.4f} | "
        f"Precision: {precision:.4f} | Recall: {recall:.4f}"
    )


def train() -> None:
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze("columns")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    baseline_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=5000,
                    random_state=RANDOM_SEED,
                    solver="liblinear",
                ),
            ),
        ]
    )
    baseline_pipeline.fit(X_train, y_train)
    evaluate_model("LogisticRegression Baseline", baseline_pipeline, X_test, y_test)

    search = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=5000,
                        random_state=RANDOM_SEED,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
        param_grid={
            "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "classifier__class_weight": [None, "balanced"],
            "classifier__penalty": ["l1", "l2"],
        },
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        error_score="raise",
    )
    search.fit(X_train, y_train)

    oof_probabilities = cross_val_predict(
        search.best_estimator_,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    threshold, cv_f2 = select_f2_threshold(y_train, oof_probabilities)
    print(
        f"Best CV PR-AUC: {search.best_score_:.4f} | "
        f"Best parameters: {search.best_params_}"
    )
    print(f"Selected OOF F2 threshold: {threshold:.4f} (F2: {cv_f2:.4f})")
    evaluate_model(
        "Tuned LogisticRegression",
        search.best_estimator_,
        X_test,
        y_test,
        threshold=threshold,
    )

    lightgbm_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    random_state=RANDOM_SEED,
                    verbose=-1,
                    n_jobs=1,
                ),
            ),
        ]
    )
    lightgbm_oof_probabilities = cross_val_predict(
        lightgbm_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    lightgbm_threshold, lightgbm_cv_f2 = select_f2_threshold(
        y_train, lightgbm_oof_probabilities
    )
    print(
        f"LightGBM OOF PR-AUC: "
        f"{average_precision_score(y_train, lightgbm_oof_probabilities):.4f}"
    )
    print(
        f"Selected LightGBM OOF F2 threshold: {lightgbm_threshold:.4f} "
        f"(F2: {lightgbm_cv_f2:.4f})"
    )
    lightgbm_pipeline.fit(X_train, y_train)
    evaluate_model(
        "Tuned LightGBM",
        lightgbm_pipeline,
        X_test,
        y_test,
        threshold=lightgbm_threshold,
    )

    churn_model = ChurnModel(
        pipeline=search.best_estimator_,
        decision_threshold=threshold,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / "churn_model.joblib"
    joblib.dump(churn_model, model_path)
    relative_model_path = model_path.relative_to(ARTIFACTS_DIR.parent)
    print(f"Saved tuned LogisticRegression pipeline to {relative_model_path}")


if __name__ == "__main__":
    train()