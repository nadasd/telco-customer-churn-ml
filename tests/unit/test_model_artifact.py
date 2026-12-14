from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.model_artifact import TelcoChurnArtifact, build_artifact_metadata


def test_artifact_converts_and_orders_raw_input_before_prediction():
    pipeline = Mock()
    pipeline.predict_proba.return_value = np.array([[0.2, 0.8]])
    artifact = TelcoChurnArtifact(
        pipeline=pipeline,
        threshold=0.5,
        raw_feature_schema=[{"name": "gender"}, {"name": "tenure"}],
        metadata={},
    )

    prediction = artifact.predict(
        context=None, model_input=[{"tenure": 12, "gender": "Female"}]
    )

    pd.testing.assert_frame_equal(
        pipeline.predict_proba.call_args.args[0],
        pd.DataFrame([{"gender": "Female", "tenure": 12}]),
    )
    assert prediction.to_dict("records") == [
        {"churn_probability": 0.8, "churn_prediction": 1}
    ]


def test_artifact_rejects_missing_and_unexpected_raw_features():
    artifact = TelcoChurnArtifact(
        pipeline=Mock(),
        threshold=0.5,
        raw_feature_schema=[{"name": "gender"}, {"name": "tenure"}],
        metadata={},
    )

    with pytest.raises(ValueError) as error:
        artifact.predict(None, pd.DataFrame([{"gender": "Female", "age": 12}]))

    assert "Missing columns: ['tenure']" in str(error.value)
    assert "Unexpected columns: ['age']" in str(error.value)
    artifact.pipeline.predict_proba.assert_not_called()


def test_artifact_metadata_converts_numpy_scalars():
    metadata = build_artifact_metadata(
        raw_feature_schema=[],
        threshold=0.5,
        model_parameters={"depth": np.int64(3)},
        test_metrics={"f1_score": np.float32(0.75)},
        artifact_version="1.0.0",
        registered_model_name="TelcoChurnXGBoost",
        random_seed=42,
    )

    assert metadata["model_parameters"]["depth"] == 3
    assert type(metadata["model_parameters"]["depth"]) is int
    assert metadata["test_metrics"]["f1_score"] == pytest.approx(0.75)
    assert type(metadata["test_metrics"]["f1_score"]) is float
