import os

import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException

from src.api.main import app
from src.model_artifact import DECISION_COLUMN, PROBABILITY_COLUMN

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


def test_api_prediction_matches_real_mlflow_artifact(monkeypatch):
    model_uri = os.getenv("TELCO_MODEL_URI")
    if not model_uri:
        pytest.skip("TELCO_MODEL_URI must identify the artifact under test")

    monkeypatch.setenv("MODEL_URI", model_uri)

    loaded_model = mlflow.pyfunc.load_model(model_uri)

    input_frame = pd.DataFrame([VALID_CUSTOMER])

    artifact_prediction = loaded_model.predict(input_frame)

    artifact_probability = float(artifact_prediction.iloc[0][PROBABILITY_COLUMN])
    artifact_decision = int(artifact_prediction.iloc[0][DECISION_COLUMN])

    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_CUSTOMER)

    assert response.status_code == 200

    api_prediction = response.json()

    assert api_prediction["churn_probability"] == pytest.approx(
        artifact_probability,
        rel=1e-12,
        abs=1e-12,
    )

    assert api_prediction["churn_prediction"] == artifact_decision
    assert api_prediction["model_uri"] == model_uri


def test_standalone_lifespan_prediction_and_metrics(monkeypatch):
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:1")
    with TestClient(app) as client:
        ready = client.get("/health")
        assert ready.status_code == 200
        info = ready.json()
        assert info["status"] == "ok"
        assert info["model_loaded"] is True
        assert info["source"] == "local"
        assert info["model_uri"] == "model"
        assert info["registered_model_name"] is None
        assert info["registered_model_version"] is None
        metadata = mlflow.models.Model.load("model/MLmodel")
        assert info["run_id"] == metadata.run_id
        assert info["model_id"] == metadata.model_id

        prediction = client.post("/predict", json=VALID_CUSTOMER)
        assert prediction.status_code == 200
        assert prediction.json()["model_uri"] == "model"
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "http_requests_total" in metrics.text
        assert 'handler="/predict"' in metrics.text


@pytest.mark.parametrize("invalid", [False, True], ids=["missing", "invalid"])
def test_standalone_startup_refuses_unusable_artifact(monkeypatch, tmp_path, invalid):
    path = tmp_path / "model"
    if invalid:
        path.mkdir()
        (path / "MLmodel").write_text("flavors: {}\n", encoding="utf-8")
    monkeypatch.setenv("MODEL_URI", str(path))
    with pytest.raises((MlflowException, OSError)), TestClient(app):
        pytest.fail("The API started without a usable model")
