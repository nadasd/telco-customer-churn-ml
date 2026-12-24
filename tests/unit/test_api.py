from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.service import LoadedModel

VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


@pytest.fixture
def client(monkeypatch):
    model = Mock(model_id="m-123", input_example=None)
    model.metadata.run_id = "run-123"
    loaded = LoadedModel(model, "registry", "TelcoChurnXGBoost", "2")
    monkeypatch.setenv("MODEL_URI", "models:/TelcoChurnXGBoost/2")
    monkeypatch.setattr("src.api.main.load_serving_model", Mock(return_value=loaded))
    with TestClient(app) as test_client:
        model.predict.assert_not_called()
        yield test_client


def test_health_reports_ready_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "source": "registry",
        "registered_model_name": "TelcoChurnXGBoost",
        "registered_model_version": "2",
        "run_id": "run-123",
        "model_id": "m-123",
        "model_uri": "models:/TelcoChurnXGBoost/2",
    }


def test_predict_returns_a_valid_prediction(client, monkeypatch):

    def fake_predict_customer(customer):
        assert customer.gender == "Female"

        return {
            "churn_probability": 0.7028,
            "churn_prediction": 1,
        }

    monkeypatch.setattr(
        "src.api.main.predict_customer",
        fake_predict_customer,
    )

    response = client.post("/predict", json=VALID_CUSTOMER)

    assert response.status_code == 200
    assert response.json() == {
        "churn_probability": 0.7028,
        "churn_prediction": 1,
        "model_uri": "models:/TelcoChurnXGBoost/2",
    }


def test_predict_rejects_an_unknown_category(client):
    invalid_customer = VALID_CUSTOMER.copy()
    invalid_customer["InternetService"] = "Satellite"

    response = client.post("/predict", json=invalid_customer)

    assert response.status_code == 422


def test_predict_returns_503_when_service_fails(client, monkeypatch):
    def unavailable_model(customer):
        raise RuntimeError("MLflow is unavailable.")

    monkeypatch.setattr(
        "src.api.main.predict_customer",
        unavailable_model,
    )

    response = client.post("/predict", json=VALID_CUSTOMER)

    assert response.status_code == 503
    assert response.json() == {
        "detail": "La prédiction est temporairement indisponible.",
    }


def test_root_reports_documentation_path(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Telco Customer Churn API",
        "documentation": "/docs",
    }


def test_health_returns_503_when_model_cannot_load(client, monkeypatch):
    monkeypatch.setenv("MODEL_URI", "models:/TelcoChurnXGBoost@champion")

    def unavailable_model(_model_uri):
        raise RuntimeError("Registry unavailable")

    monkeypatch.setattr("src.api.main.load_serving_model", unavailable_model)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Le modèle n'est pas disponible."}
