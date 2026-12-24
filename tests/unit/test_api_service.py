from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import service
from src.api.main import app

CHAMPION = "models:/TelcoChurnXGBoost@champion"


@pytest.fixture(autouse=True)
def isolate_model_caches():
    service._alias_cache.clear()
    service._load_cached_model.cache_clear()
    yield
    service._alias_cache.clear()
    service._load_cached_model.cache_clear()


@pytest.fixture
def clock(monkeypatch):
    timer = Mock(return_value=100.0)
    monkeypatch.setattr(service, "monotonic", timer)
    return timer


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
def test_resolve_model_uri_leaves_concrete_uris_unchanged(monkeypatch, model_uri):
    client = Mock()
    monkeypatch.setattr(service, "MlflowClient", client)
    assert service.resolve_model_uri(model_uri) == model_uri
    client.assert_not_called()


def test_resolve_model_uri_uses_registry_alias(monkeypatch):
    registry = Mock()
    registry.get_model_version_by_alias.return_value.version = "4"
    client = Mock(return_value=registry)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///isolated.db")
    monkeypatch.setattr(service, "MlflowClient", client)

    resolved = service.resolve_model_uri(CHAMPION)

    assert resolved == "models:/TelcoChurnXGBoost/4"
    assert service.resolve_model_uri(CHAMPION) == resolved
    client.assert_called_once_with(tracking_uri="sqlite:///isolated.db")
    registry.get_model_version_by_alias.assert_called_once_with(
        name="TelcoChurnXGBoost", alias="champion"
    )


def test_registry_keys_isolate_models_and_aliases(monkeypatch):
    lookup = Mock(side_effect=[Mock(version=str(i)) for i in (4, 5, 6)])
    client = Mock(get_model_version_by_alias=lookup)
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=client))
    assert service.resolve_model_uri(CHAMPION) == "models:/TelcoChurnXGBoost/4"
    candidate = "models:/TelcoChurnXGBoost@candidate"
    assert service.resolve_model_uri(candidate) == "models:/TelcoChurnXGBoost/5"
    assert service.resolve_model_uri("models:/Other@champion") == "models:/Other/6"


def test_tracking_uris_isolate_identical_model_versions(monkeypatch):
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "4"
    client.get_model_version.side_effect = [entry("4"), entry("4")]
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=client))
    monkeypatch.setattr(service.mlflow, "set_tracking_uri", Mock())
    loader = Mock(side_effect=[fake_model("4"), fake_model("4")])
    monkeypatch.setattr(service.mlflow.pyfunc, "load_model", loader)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://registry-a")
    first = service.load_model(CHAMPION)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://registry-b")
    assert service.load_model(CHAMPION) is not first
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://registry-a")
    assert service.load_model(CHAMPION) is first
    assert client.get_model_version_by_alias.call_count == 2


def test_alias_cache_evicts_old_entries(monkeypatch, clock):
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "4"
    client.get_model_version.side_effect = [entry("4"), entry("4")]
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=client))
    service.resolve_model_uri(CHAMPION)
    for i in range(service._ALIAS_CACHE_SIZE):
        service.resolve_model_uri(f"models:/Other{i}@champion")
    service.resolve_model_uri(CHAMPION)
    assert client.get_model_version_by_alias.call_count == service._ALIAS_CACHE_SIZE + 2


def test_concurrent_alias_refresh_uses_one_lookup(monkeypatch, clock):
    client = Mock()
    lookup = client.get_model_version_by_alias
    lookup.return_value.version = "4"
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=client))
    service.resolve_model_uri(CHAMPION)
    clock.return_value += 5
    ready = Barrier(8, timeout=5)
    started = Event()
    release = Event()

    def refresh(**kwargs):
        started.set()
        assert release.wait(timeout=5)
        return Mock(version="5")

    def resolve():
        ready.wait()
        return service.resolve_model_uri(CHAMPION)

    lookup.side_effect = refresh
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(resolve) for _ in range(8)]
        assert started.wait(timeout=5)
        release.set()
        assert {f.result() for f in futures} == {"models:/TelcoChurnXGBoost/5"}
    assert lookup.call_count == 2  # Initial lookup and one refresh.


def test_failed_refresh_propagates_and_can_retry(monkeypatch, clock):
    client = Mock()
    client.get_model_version_by_alias.side_effect = [
        Mock(version="4"),
        RuntimeError("registry unavailable"),
        Mock(version="5"),
    ]
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=client))
    service.resolve_model_uri(CHAMPION)
    clock.return_value += 5
    with pytest.raises(RuntimeError, match="registry unavailable"):
        service.resolve_model_uri(CHAMPION)
    assert service.resolve_model_uri(CHAMPION) == "models:/TelcoChurnXGBoost/5"


def test_load_model_re_resolves_alias_after_promotion(monkeypatch, clock):
    previous_tracking_uri = service.mlflow.get_tracking_uri()
    registry = Mock()
    registry.get_model_version_by_alias.return_value.version = "4"
    registry.get_model_version.side_effect = [entry("4"), entry("5")]
    loader = Mock(side_effect=[fake_model("4"), fake_model("5")])
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=registry))
    monkeypatch.setattr(service.mlflow.pyfunc, "load_model", loader)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///isolated.db")
    try:
        old_model = service.load_model(CHAMPION)
        registry.get_model_version_by_alias.return_value.version = "5"
        clock.return_value = 104.999
        assert service.load_model(CHAMPION) is old_model
        assert registry.get_model_version_by_alias.call_count == 1
        clock.return_value = 105.0
        new_model = service.load_model(CHAMPION)

        assert old_model is not new_model
        clock.return_value = 110.0
        assert service.load_model(CHAMPION) is new_model
        assert registry.get_model_version_by_alias.call_count == 3
        assert [args.args[0] for args in loader.call_args_list] == [
            "models:/TelcoChurnXGBoost/4",
            "models:/TelcoChurnXGBoost/5",
        ]
    finally:
        service.mlflow.set_tracking_uri(previous_tracking_uri)


def entry(version):
    result = Mock(version=version, run_id=f"run-{version}", model_id=f"m-{version}")
    result.name = "TelcoChurnXGBoost"
    return result


def fake_model(version):
    model = Mock(model_id=f"m-{version}", input_example=object())
    model.metadata.run_id = f"run-{version}"
    return model


def test_champion_lifespan_and_health_follow_loaded_version(monkeypatch, clock):
    registry = Mock()
    registry.get_model_version_by_alias.side_effect = [entry("4"), entry("5")]
    registry.get_model_version.side_effect = [entry("4"), entry("5")]
    first, second = fake_model("4"), fake_model("5")
    loader = Mock(side_effect=[first, second])
    monkeypatch.setenv("MODEL_URI", CHAMPION)
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=registry))
    monkeypatch.setattr(service.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(service.mlflow.pyfunc, "load_model", loader)
    with TestClient(app) as client:
        first.predict.assert_called_once_with(first.input_example)
        loader.assert_called_once_with("models:/TelcoChurnXGBoost/4")
        for moment, version, model in [(104.9, "4", first), (105, "5", second)]:
            clock.return_value = moment
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json() == {
                "status": "ok",
                "model_loaded": True,
                "model_uri": CHAMPION,
                "source": "registry",
                "registered_model_name": "TelcoChurnXGBoost",
                "registered_model_version": version,
                "run_id": f"run-{version}",
                "model_id": f"m-{version}",
            }
            assert service.load_model(CHAMPION) is model
        assert loader.call_count == 2


@pytest.mark.parametrize("field", ["run_id", "model_id", "version"])
def test_startup_rejects_inconsistent_registry_identity(monkeypatch, field):
    registered = entry("4")
    setattr(registered, field, "wrong")
    registry = Mock()
    registry.get_model_version.return_value = registered
    monkeypatch.setenv("MODEL_URI", "models:/TelcoChurnXGBoost/4")
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=registry))
    monkeypatch.setattr(service.mlflow, "set_tracking_uri", Mock())
    loader = Mock(return_value=fake_model("4"))
    monkeypatch.setattr(service.mlflow.pyfunc, "load_model", loader)
    with pytest.raises(RuntimeError, match="version"), TestClient(app):
        pytest.fail("An inconsistent model must never start serving")
    assert service._load_cached_model.cache_info().currsize == 0
