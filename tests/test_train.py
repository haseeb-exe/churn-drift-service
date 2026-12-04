import numpy as np
import pandas as pd

from src.models.train import build_preprocessor, select_f2_threshold


def test_select_f2_threshold_favors_recall() -> None:
    y_true = pd.Series([1, 0, 1, 1])
    probabilities = np.array([0.9, 0.8, 0.4, 0.3])

    threshold, f2 = select_f2_threshold(y_true, probabilities)

    assert threshold == 0.3
    assert f2 == 0.9375


def test_select_f2_threshold_handles_zero_recall_candidates() -> None:
    y_true = pd.Series([0, 1])
    probabilities = np.array([0.9, 0.1])

    threshold, f2 = select_f2_threshold(y_true, probabilities)

    assert threshold == 0.1
    assert np.isclose(f2, 5 / 6)


def test_preprocessor_imputes_missing_numeric_values() -> None:
    X_train = pd.DataFrame(
        {
            "tenure": [1, 2],
            "TotalCharges": [10.0, np.nan],
            "Contract": ["Month-to-month", "One year"],
        }
    )

    transformed = build_preprocessor(X_train).fit_transform(X_train)
    values = transformed.toarray() if hasattr(transformed, "toarray") else transformed

    assert np.isfinite(values).all()
