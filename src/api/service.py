
import os
from functools import lru_cache
from typing import Any

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient

from src.api.schemas import CustomerInput


def get_model_uri() -> str:
    return os.getenv(
        "MODEL_URI",
        "models:/TelcoChurnXGBoost@champion",
    )


def get_tracking_uri() -> str:
    return os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5000",
    )


def resolve_model_uri(model_uri: str) -> str:
    """Resolve a registry alias to a concrete model version."""

    if not model_uri.startswith("models:/") or "@" not in model_uri:
        return model_uri

    model_name, alias = model_uri.removeprefix(
        "models:/"
    ).rsplit("@", 1)

    client = MlflowClient(
        tracking_uri=get_tracking_uri()
    )

    version = client.get_model_version_by_alias(
        name=model_name,
        alias=alias,
    )

    return f"models:/{model_name}/{version.version}"


@lru_cache(maxsize=8)
def _load_cached_model(model_uri: str) -> Any:
    return mlflow.pyfunc.load_model(model_uri)


def load_model(model_uri: str) -> Any:
    """Resolve the current alias and load its model version."""

    mlflow.set_tracking_uri(get_tracking_uri())

    resolved_uri = resolve_model_uri(model_uri)

    return _load_cached_model(resolved_uri)


def predict_customer(
    customer: CustomerInput,
) -> dict[str, float | int]:

    input_frame = pd.DataFrame(
        [customer.model_dump()]
    )

    prediction_frame = load_model(
        get_model_uri()
    ).predict(input_frame)

    expected_columns = {
        "churn_probability",
        "churn_prediction",
    }

    if not isinstance(prediction_frame, pd.DataFrame):
        raise TypeError(
            "The model artifact must return a DataFrame."
        )

    if not expected_columns.issubset(
        prediction_frame.columns
    ):
        raise RuntimeError(
    "La sortie de l'artefact ne respecte pas le contrat attendu."
)

    result = prediction_frame.iloc[0]

    return {
        "churn_probability": float(
            result["churn_probability"]
        ),
        "churn_prediction": int(
            result["churn_prediction"]
        ),
    }
