import os
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient

from src.api.schemas import CustomerInput

_ALIAS_TTL_SECONDS = 5
_ALIAS_CACHE_SIZE = 8
_alias_cache: OrderedDict[tuple[str, str, str], tuple[float, str]] = OrderedDict()
_alias_lock = Lock()


def get_model_uri() -> str:
    return os.getenv("MODEL_URI", "model")


def get_tracking_uri() -> str:
    return os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5000",
    )


def resolve_model_uri(model_uri: str) -> str:
    """Resolve aliases on demand. Champion promotions may take up to five
    seconds to become visible to new requests in this process.
    """

    if not model_uri.startswith("models:/") or "@" not in model_uri:
        return model_uri

    model_name, alias = model_uri.removeprefix("models:/").rsplit("@", 1)

    tracking_uri = get_tracking_uri()
    key = (tracking_uri, model_name, alias)

    # Hold the lock through refresh so concurrent misses share one lookup.
    with _alias_lock:
        now = monotonic()
        cached = _alias_cache.get(key)
        if cached is not None and now < cached[0]:
            _alias_cache.move_to_end(key)
            return cached[1]

        client = MlflowClient(tracking_uri=tracking_uri)
        version = client.get_model_version_by_alias(name=model_name, alias=alias)
        resolved = f"models:/{model_name}/{version.version}"
        _alias_cache[key] = (now + _ALIAS_TTL_SECONDS, resolved)
        _alias_cache.move_to_end(key)
        if len(_alias_cache) > _ALIAS_CACHE_SIZE:
            _alias_cache.popitem(last=False)
        return resolved


@dataclass(frozen=True)
class LoadedModel:
    model: mlflow.pyfunc.PyFuncModel
    source: str
    registered_model_name: str | None = None
    registered_model_version: str | None = None


@lru_cache(maxsize=8)
def _load_cached_model(model_uri: str, tracking_uri: str) -> LoadedModel:
    # The same concrete version can refer to different models across registries.
    scheme = urlsplit(model_uri).scheme
    local = scheme in ("", "file") or len(scheme) == 1  # Windows drive
    if not local:
        mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.pyfunc.load_model(model_uri)
    if not model_uri.startswith("models:/"):
        return LoadedModel(model, "local" if local else "mlflow")

    name, _, version = model_uri.removeprefix("models:/").partition("/")
    if not version.isdecimal():  # e.g. an MLflow logged model ID
        return LoadedModel(model, "mlflow")

    entry = MlflowClient(tracking_uri=tracking_uri).get_model_version(name, version)
    if entry.name != name or str(entry.version) != version:
        raise RuntimeError("Unexpected MLflow registry version.")
    if entry.run_id and entry.run_id != model.metadata.run_id:
        raise RuntimeError("Loaded model run ID differs from the registered version.")
    if entry.model_id and entry.model_id != model.model_id:
        raise RuntimeError("Loaded model ID differs from the registered version.")
    if not entry.run_id and not entry.model_id:
        raise RuntimeError("Cannot verify the identity of the registered model.")
    return LoadedModel(model, "registry", entry.name, str(entry.version))


def load_serving_model(model_uri: str) -> LoadedModel:
    return _load_cached_model(resolve_model_uri(model_uri), get_tracking_uri())


def load_model(model_uri: str) -> Any:
    """Resolve the current alias and load its model version."""

    return load_serving_model(model_uri).model


def predict_customer(
    customer: CustomerInput,
) -> dict[str, float | int]:

    input_frame = pd.DataFrame([customer.model_dump()])

    prediction_frame = load_model(get_model_uri()).predict(input_frame)

    expected_columns = {
        "churn_probability",
        "churn_prediction",
    }

    if not isinstance(prediction_frame, pd.DataFrame):
        raise TypeError("The model artifact must return a DataFrame.")

    if not expected_columns.issubset(prediction_frame.columns):
        raise RuntimeError(
            "La sortie de l'artefact ne respecte pas le contrat attendu."
        )

    result = prediction_frame.iloc[0]

    return {
        "churn_probability": float(result["churn_probability"]),
        "churn_prediction": int(result["churn_prediction"]),
    }
