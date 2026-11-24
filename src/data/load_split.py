import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ID_COL,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_SIZE,
)


def load_and_split() -> None:
    df = pd.read_csv(RAW_DATA_PATH)

    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # Coerce blank strings/whitespace in TotalCharges to NaN, then fill with median
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Convert target labels ("Yes" / "No") to binary integers (1 / 0)
    y = (df[TARGET_COL].astype(str).str.strip() == "Yes").astype(int)
    X = df.drop(columns=[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    print(
        f"Saved splits to {PROCESSED_DIR} | "
        f"Train rows: {len(X_train)}, Test rows: {len(X_test)}"
    )


if __name__ == "__main__":
    load_and_split()