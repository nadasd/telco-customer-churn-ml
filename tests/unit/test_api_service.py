from unittest.mock import Mock

import pandas as pd
import pytest

from src.api import service


def test_get_tracking_uri_defaults_when_environment_variable_is_absent(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    assert service.get_tracking_uri() == "http://127.0.0.1:5000"


def test_get_tracking_uri_uses_environment_variable(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example:5000")

    assert service.get_tracking_uri() == "http://mlflow.example:5000"


def test_predict_customer_converts_mocked_model_prediction(monkeypatch):
    customer = Mock()
    customer.model_dump.return_value = {"gender": "Female"}
    model = Mock()
    model.predict.return_value = pd.DataFrame(
        {"churn_probability": ["0.7028"], "churn_prediction": ["1"]}
    )
    load_model = Mock(return_value=model)
    monkeypatch.setenv("MODEL_URI", "models:/unit-test")
    monkeypatch.setattr(service, "load_model", load_model)

    result = service.predict_customer(customer)

    assert result == {"churn_probability": 0.7028, "churn_prediction": 1}
    assert type(result["churn_probability"]) is float
    assert type(result["churn_prediction"]) is int
    load_model.assert_called_once_with("models:/unit-test")
    pd.testing.assert_frame_equal(
        model.predict.call_args.args[0], pd.DataFrame([{"gender": "Female"}])
    )


def test_predict_customer_rejects_non_dataframe_output(monkeypatch):
    model = Mock()
    model.predict.return_value = [0.7028, 1]
    monkeypatch.setattr(service, "load_model", Mock(return_value=model))
    customer = Mock()
    customer.model_dump.return_value = {"gender": "Female"}

    with pytest.raises(TypeError, match="DataFrame"):
        service.predict_customer(customer)


def test_predict_customer_rejects_missing_prediction_columns(monkeypatch):
    model = Mock()
    model.predict.return_value = pd.DataFrame({"churn_probability": [0.7028]})
    monkeypatch.setattr(service, "load_model", Mock(return_value=model))
    customer = Mock()
    customer.model_dump.return_value = {"gender": "Female"}

    with pytest.raises(RuntimeError, match="contrat attendu"):
        service.predict_customer(customer)


@pytest.mark.parametrize("model_uri", ["model", "models:/TelcoChurnXGBoost/4"])
def test_resolve_model_uri_leaves_concrete_uris_unchanged(model_uri):
    assert service.resolve_model_uri(model_uri) == model_uri


def test_resolve_model_uri_uses_registry_alias(monkeypatch):
    registry = Mock()
    registry.get_model_version_by_alias.return_value.version = "4"
    client = Mock(return_value=registry)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///isolated.db")
    monkeypatch.setattr(service, "MlflowClient", client)

    resolved = service.resolve_model_uri("models:/TelcoChurnXGBoost@champion")

    assert resolved == "models:/TelcoChurnXGBoost/4"
    client.assert_called_once_with(tracking_uri="sqlite:///isolated.db")
    registry.get_model_version_by_alias.assert_called_once_with(
        name="TelcoChurnXGBoost", alias="champion"
    )


def test_load_model_re_resolves_alias_after_promotion(monkeypatch):
    previous_tracking_uri = service.mlflow.get_tracking_uri()
    registry = Mock()
    registry.get_model_version_by_alias.return_value.version = "4"
    loader = Mock(side_effect=[object(), object()])
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=registry))
    monkeypatch.setattr(service.mlflow.pyfunc, "load_model", loader)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///isolated.db")
    service._load_cached_model.cache_clear()
    try:
        uri = "models:/TelcoChurnXGBoost@champion"
        old_model = service.load_model(uri)
        registry.get_model_version_by_alias.return_value.version = "5"
        new_model = service.load_model(uri)

        assert old_model is not new_model
        assert [args.args[0] for args in loader.call_args_list] == [
            "models:/TelcoChurnXGBoost/4",
            "models:/TelcoChurnXGBoost/5",
        ]
    finally:
        service._load_cached_model.cache_clear()
        service.mlflow.set_tracking_uri(previous_tracking_uri)
