import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import PROCESSED_DIR, REPORTS_DIR


def run_drift_check(charge_multiplier: float = 1.4) -> None:
    reference_path = PROCESSED_DIR / "X_train.csv"
    current_path = PROCESSED_DIR / "X_test.csv"

    if not reference_path.exists() or not current_path.exists():
        raise FileNotFoundError(
            "Processed train/test splits not found. Run `python -m src.data.load_split` first."
        )

    reference_df = pd.read_csv(reference_path)
    current_df = pd.read_csv(current_path).copy()

    # Simulate distribution shift in monthly billing to test drift detection
    if "MonthlyCharges" in current_df.columns:
        current_df["MonthlyCharges"] = current_df["MonthlyCharges"] * charge_multiplier

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_html = REPORTS_DIR / "drift_report.html"

    report = Report([DataDriftPreset()])
    evaluation = report.run(current_data=current_df, reference_data=reference_df)
    evaluation.save_html(str(output_html))

    print(f"Drift report saved to {output_html}")


if __name__ == "__main__":
    run_drift_check()