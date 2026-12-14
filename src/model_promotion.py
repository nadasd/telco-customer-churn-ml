"""Promote accepted MLflow model versions using validation metrics."""

import math

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


def _score(run, selection_metric: str) -> float | None:
    metric_name = "f1_score" if selection_metric == "f1" else selection_metric
    value = run.data.metrics.get(f"validation_{metric_name}")
    if value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) and 0 <= score <= 1 else None


def _record_result(client: MlflowClient, run_id: str, result: dict) -> dict:
    for key, value in result.items():
        client.set_tag(run_id, f"promotion_{key}", str(value))
    return result


def promote_registered_model(
    client: MlflowClient,
    model_name: str,
    version: str | int,
    selection_metric: str,
) -> dict:
    """Assign an accepted candidate, then promote only on a better validation score."""
    candidate = client.get_model_version(model_name, str(version))
    run = client.get_run(candidate.run_id)
    result = {
        "status": "BLOCKED",
        "reason": "",
        "selection_metric": selection_metric,
        "candidate_version": str(candidate.version),
        "candidate_score": None,
        "champion_version": None,
        "champion_score": None,
    }

    if run.data.tags.get("model_acceptance_status") != "ACCEPTED":
        result["reason"] = "Candidate run is not accepted."
        return _record_result(client, run.info.run_id, result)

    candidate_score = _score(run, selection_metric)
    result["candidate_score"] = candidate_score
    client.set_registered_model_alias(model_name, "candidate", str(candidate.version))

    if candidate_score is None:
        result["reason"] = "Candidate validation metric is missing or invalid."
        return _record_result(client, run.info.run_id, result)

    try:
        champion = client.get_model_version_by_alias(model_name, "champion")
    except MlflowException as exc:
        if (
            exc.error_code != "INVALID_PARAMETER_VALUE"
            or "Registered model alias champion not found." not in str(exc)
        ):
            raise
        champion = None

    if champion is not None:
        result["champion_version"] = str(champion.version)
        champion_run = client.get_run(champion.run_id)
        champion_score = _score(champion_run, selection_metric)
        result["champion_score"] = champion_score
        if champion_score is None:
            result["reason"] = "Champion validation metric is missing or invalid."
            return _record_result(client, run.info.run_id, result)
        if candidate_score <= champion_score:
            result["status"] = "RETAINED"
            result["reason"] = "Candidate did not exceed Champion validation score."
            return _record_result(client, run.info.run_id, result)

    client.set_registered_model_alias(model_name, "champion", str(candidate.version))
    result["status"] = "PROMOTED"
    result["reason"] = (
        "First accepted Champion."
        if champion is None
        else "Candidate validation score exceeded Champion."
    )
    return _record_result(client, run.info.run_id, result)
