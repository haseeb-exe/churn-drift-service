from pathlib import Path
import joblib
import pandas as pd
ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"

# Root directory of the project (churn-drift-service/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Data paths
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Output paths
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"

# Dataset & modeling constants
ID_COL = "customerID"
TARGET_COL = "Churn"
TEST_SIZE = 0.2
RANDOM_SEED = 42
DECISION_THRESHOLD = 0.5