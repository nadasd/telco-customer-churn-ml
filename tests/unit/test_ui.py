from unittest.mock import Mock

import pytest

from src.ui import app


@pytest.fixture
def customer_inputs():
    return (
        "Female",
        0,
        "Yes",
        "No",
        12,
        "Yes",
        "No",
        "Fiber optic",
        "No",
        "Yes",
        "No",
        "No",
        "Yes",
        "Yes",
        "Month-to-month",
        "Yes",
        "Electronic check",
        85.50,
        1026.00,
    )


def test_ui_prediction_calls_api(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "churn_probability": 0.645886242389679,
                "churn_prediction": 1,
                "model_uri": "/app/model",
            }

    def fake_post(url, json, timeout):
        assert url.endswith("/predict")
        assert timeout == 30
        assert len(json) == 19
        assert json["gender"] == "Female"
        return FakeResponse()

    monkeypatch.setattr(app.requests, "post", fake_post)

    probability, decision = app.predict_churn(
        "Female",
        0,
        "Yes",
        "No",
        12,
        "Yes",
        "No",
        "Fiber optic",
        "No",
        "Yes",
        "No",
        "No",
        "Yes",
        "Yes",
        "Month-to-month",
        "Yes",
        "Electronic check",
        85.50,
        1026.00,
    )

    assert probability == "64.59%"
    assert "at risk" in decision


def test_ui_prediction_reports_customer_likely_to_stay(monkeypatch, customer_inputs):
    response = Mock()
    response.json.return_value = {
        "churn_probability": 0.12,
        "churn_prediction": 0,
    }
    monkeypatch.setattr(app.requests, "post", Mock(return_value=response))

    probability, decision = app.predict_churn(*customer_inputs)

    assert probability == "12.00%"
    assert "likely to stay" in decision
    response.raise_for_status.assert_called_once_with()


def test_ui_prediction_reports_api_connection_failure(monkeypatch, customer_inputs):
    def unavailable_api(_url, **_kwargs):
        raise app.requests.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(app.requests, "post", unavailable_api)

    with pytest.raises(app.gr.Error, match="Prediction API unavailable"):
        app.predict_churn(*customer_inputs)
