from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import scripts.run_pipeline as pipeline


@pytest.fixture
def stubbed_pipeline(monkeypatch, tmp_path):
    """Keep the orchestration real while isolating training, files, and MLflow."""
    raw = pd.DataFrame({"customerID": ["C1"], "Churn": ["No"]})
    features = pd.DataFrame({"tenure": [1, 2]})
    labels = pd.Series([0, 1])
    model = Mock()
    model.predict_proba.return_value = np.array([[0.7, 0.3], [0.2, 0.8]])
    preprocessor = Mock()
    artifact = Mock()
    artifact.predict.return_value = pd.DataFrame(
        {"churn_probability": [0.8], "churn_prediction": [1]}
    )
    mlflow = Mock()
    mlflow.start_run.return_value = nullcontext()
    mlflow.pyfunc.log_model.return_value = SimpleNamespace(
        model_uri="runs:/candidate/model", registered_model_version="9"
    )

    def metrics(dataset_name):
        return {
            "accuracy": 0.8,
            "precision": 0.5,
            "recall": 0.9,
            "f1_score": 0.65 if dataset_name == "Train" else 0.6,
            "roc_auc": 0.8,
            "pr_auc": 0.8,
            "predicted_positive_rate": 0.5,
            "tn": 1,
            "fp": 0,
            "fn": 0,
            "tp": 1,
        }

    evaluation = Mock(side_effect=lambda **kwargs: metrics(kwargs["dataset_name"]))
    training = Mock(
        return_value=(
            model,
            preprocessor,
            features,
            features,
            features,
            labels,
            labels,
            labels,
        )
    )
    promotion = Mock(return_value={"status": "PROMOTED", "candidate_version": "9"})
    patches = {
        "mlflow": mlflow,
        "tracking_uri": "sqlite:///isolated.db",
        "load_data": Mock(return_value=raw),
        "build_raw_input_example": Mock(return_value=features.iloc[[0]]),
        "clean_data": Mock(return_value=features),
        "validate_data": Mock(return_value=True),
        "split_data": Mock(
            return_value=(
                features,
                features,
                features,
                labels,
                labels,
                labels,
            )
        ),
        "create_preprocessor": Mock(return_value=preprocessor),
        "tune_model": Mock(return_value=({"n_estimators": 10}, 0.7)),
        "evaluate_cv_stability": Mock(
            return_value={
                "scoring": "recall",
                "mean": 0.7,
                "std": 0.02,
            }
        ),
        "train_model": training,
        "select_threshold": Mock(return_value=0.5),
        "evaluate_model": evaluation,
        "create_validation_artifacts": Mock(),
        "get_git_commit": Mock(return_value="abc123"),
        "build_raw_feature_schema": Mock(return_value=[{"name": "tenure"}]),
        "build_serving_pipeline": Mock(return_value=Mock()),
        "build_artifact_metadata": Mock(return_value={}),
        "TelcoChurnArtifact": Mock(return_value=artifact),
        "build_mlflow_schema": Mock(),
        "ModelSignature": Mock(),
        "MlflowClient": Mock(return_value=Mock()),
        "promote_registered_model": promotion,
    }
    for name, value in patches.items():
        monkeypatch.setattr(pipeline, name, value)
    monkeypatch.setattr(
        pipeline.tempfile, "TemporaryDirectory", lambda: nullcontext(tmp_path)
    )
    return SimpleNamespace(
        mlflow=mlflow,
        evaluation=evaluation,
        promotion=promotion,
        training=training,
        validation=patches["validate_data"],
        mlflow_client=patches["MlflowClient"].return_value,
    )


def test_pipeline_rejects_invalid_data_before_training(stubbed_pipeline):
    stubbed_pipeline.validation.return_value = False

    with pytest.raises(ValueError, match="Data validation failed"):
        pipeline.main()

    stubbed_pipeline.training.assert_not_called()
    stubbed_pipeline.mlflow.pyfunc.log_model.assert_not_called()


def test_rejected_pipeline_run_keeps_metrics_without_registration(stubbed_pipeline):
    original_metrics = stubbed_pipeline.evaluation.side_effect

    def evaluate(**kwargs):
        result = original_metrics(**kwargs)
        if kwargs["dataset_name"] == "Validation":
            result["precision"] = 0.2
        return result

    stubbed_pipeline.evaluation.side_effect = evaluate

    results = pipeline.main()

    assert results["precision"] == 0.5
    stubbed_pipeline.mlflow.log_metrics.assert_called_once()
    stubbed_pipeline.mlflow.log_artifacts.assert_called_once()
    stubbed_pipeline.mlflow.set_tag.assert_any_call(
        "model_acceptance_status", "REJECTED"
    )
    stubbed_pipeline.mlflow.pyfunc.log_model.assert_not_called()
    stubbed_pipeline.promotion.assert_not_called()


def test_accepted_pipeline_registers_once_then_promotes(stubbed_pipeline):
    results = pipeline.main()

    assert results["f1_score"] == 0.6
    stubbed_pipeline.mlflow.pyfunc.log_model.assert_called_once()
    stubbed_pipeline.mlflow.set_tag.assert_any_call(
        "model_acceptance_status", "ACCEPTED"
    )
    stubbed_pipeline.mlflow.set_tag.assert_any_call("registered_model_version", "9")
    stubbed_pipeline.promotion.assert_called_once_with(
        client=stubbed_pipeline.mlflow_client,
        model_name="TelcoChurnXGBoost",
        version="9",
        selection_metric="f1",
    )
    calls = stubbed_pipeline.mlflow.mock_calls
    logged_at = next(i for i, item in enumerate(calls) if item[0] == "log_metrics")
    registered_at = next(
        i for i, item in enumerate(calls) if item[0] == "pyfunc.log_model"
    )
    assert logged_at < registered_at
