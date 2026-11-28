# Churn Drift Service

An end-to-end customer churn prediction service built with **FastAPI**, **LightGBM**, and **Evidently AI**, backed by **Pydantic** request validation, **Pytest** API tests, and a **GitHub Actions** CI pipeline.

## Project Structure

```text
c-d-s/
├── .github/
│   └── workflows/
│       └── ci.yml          # Automated test runner on pushes and pull requests
├── artifacts/
│   └── churn_model.joblib  # Trained model artifact (gitignored; generated locally)
├── data/
│   ├── raw/                # Raw input datasets (gitignored)
│   └── processed/          # Preprocessed datasets (gitignored)
├── reports/                # Generated Evidently drift reports (gitignored)
├── src/
│   ├── api/
│   │   └── main.py         # FastAPI app, /health and /predict endpoints
│   ├── models/
│   │   └── train.py        # Model training pipeline
│   ├── monitoring/         # Drift evaluation logic with Evidently AI
│   └── config.py           # Shared paths and decision threshold configuration
├── tests/
│   └── test_api.py         # Endpoint and schema tests with monkeypatched model
└── requirements.txt