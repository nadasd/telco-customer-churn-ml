from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api.schemas import CustomerInput


def test_mounted_form_shares_api_lifespan(monkeypatch):
    from src.api.web import app

    warm = Mock()
    monkeypatch.setattr("src.api.main.warm_model", warm)
    with TestClient(app) as client:
        page = client.get("/ui")
        assert page.status_code == 200
        assert "gradio-app" in page.text
        config = client.get("/ui/config").json()
        callbacks = [
            dep for dep in config["dependencies"] if dep["api_name"] == "predict_churn"
        ]
        assert len(callbacks) == 1
        assert len(callbacks[0]["inputs"]) == len(CustomerInput.model_fields) == 19
        assert "/predict" in client.get("/openapi.json").json()["paths"]
        assert client.get("/metrics").status_code == 200
    warm.assert_called_once_with()
