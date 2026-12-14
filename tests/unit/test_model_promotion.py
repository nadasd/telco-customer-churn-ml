from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

from src.model_promotion import promote_registered_model


def make_run(run_id, score, accepted=True):
    metrics = {} if score is None else {"validation_f1_score": score}
    tags = {"model_acceptance_status": "ACCEPTED" if accepted else "REJECTED"}
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id),
        data=SimpleNamespace(metrics=metrics, tags=tags),
    )


def make_client(candidate_score=0.65, champion_score=0.60, accepted=True):
    client = Mock()
    client.get_model_version.return_value = SimpleNamespace(
        version="5", run_id="candidate-run"
    )
    client.get_model_version_by_alias.return_value = SimpleNamespace(
        version="4", run_id="champion-run"
    )
    client.get_run.side_effect = lambda run_id: {
        "candidate-run": make_run("candidate-run", candidate_score, accepted),
        "champion-run": make_run("champion-run", champion_score),
    }[run_id]
    return client


def promote(client):
    return promote_registered_model(client, "TelcoChurnXGBoost", "5", "f1")


def test_first_accepted_model_becomes_champion():
    client = make_client()
    client.get_model_version_by_alias.side_effect = MlflowException(
        "Registered model alias champion not found.",
        error_code=INVALID_PARAMETER_VALUE,
    )

    result = promote(client)

    assert result["status"] == "PROMOTED"
    assert result["champion_version"] is None
    assert client.set_registered_model_alias.call_args_list == [
        call("TelcoChurnXGBoost", "candidate", "5"),
        call("TelcoChurnXGBoost", "champion", "5"),
    ]


def test_better_candidate_replaces_champion_and_records_scores():
    client = make_client(candidate_score=0.65, champion_score=0.60)

    result = promote(client)

    assert result["status"] == "PROMOTED"
    assert result["candidate_score"] == 0.65
    assert result["champion_score"] == 0.60
    assert result["champion_version"] == "4"
    client.set_registered_model_alias.assert_any_call(
        "TelcoChurnXGBoost", "champion", "5"
    )
    client.set_tag.assert_any_call("candidate-run", "promotion_status", "PROMOTED")


@pytest.mark.parametrize("candidate_score", [0.55, 0.60])
def test_weaker_or_equal_candidate_keeps_champion(candidate_score):
    client = make_client(candidate_score=candidate_score, champion_score=0.60)

    result = promote(client)

    assert result["status"] == "RETAINED"
    client.set_registered_model_alias.assert_called_once_with(
        "TelcoChurnXGBoost", "candidate", "5"
    )


def test_rejected_model_never_updates_aliases():
    client = make_client(accepted=False)

    result = promote(client)

    assert result["status"] == "BLOCKED"
    client.set_registered_model_alias.assert_not_called()
    client.get_model_version_by_alias.assert_not_called()


@pytest.mark.parametrize("score", [None, float("nan"), float("inf")])
def test_missing_or_invalid_candidate_metric_blocks_promotion(score):
    client = make_client(candidate_score=score)

    result = promote(client)

    assert result["status"] == "BLOCKED"
    assert "missing or invalid" in result["reason"]
    client.set_registered_model_alias.assert_called_once_with(
        "TelcoChurnXGBoost", "candidate", "5"
    )
    client.get_model_version_by_alias.assert_not_called()


def test_missing_champion_metric_preserves_previous_champion():
    client = make_client(champion_score=None)

    result = promote(client)

    assert result["status"] == "BLOCKED"
    assert result["champion_version"] == "4"
    assert "Champion validation metric" in result["reason"]
    client.set_registered_model_alias.assert_called_once_with(
        "TelcoChurnXGBoost", "candidate", "5"
    )


@pytest.mark.parametrize("score", ["invalid", object()])
def test_non_numeric_candidate_metric_blocks_promotion(score):
    client = make_client(candidate_score=score)

    result = promote(client)

    assert result["status"] == "BLOCKED"
    client.get_model_version_by_alias.assert_not_called()


def test_unrelated_registry_error_is_not_treated_as_missing_champion():
    client = make_client()
    client.get_model_version_by_alias.side_effect = MlflowException(
        "Registry configuration is invalid.", error_code=INVALID_PARAMETER_VALUE
    )

    with pytest.raises(MlflowException, match="Registry configuration"):
        promote(client)

    client.set_registered_model_alias.assert_called_once_with(
        "TelcoChurnXGBoost", "candidate", "5"
    )
