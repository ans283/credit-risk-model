"""One place to configure MLflow (local SQLite file unless MLFLOW_TRACKING_URI is set)."""
import os

import mlflow

from credit_risk.config import PROJECT_ROOT


def setup_mlflow() -> None:
    default = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default))
    mlflow.set_experiment("credit-risk")
