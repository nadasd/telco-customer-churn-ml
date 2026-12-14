"""Exercise alias changes against a real, isolated MLflow registry."""

from mlflow import MlflowClient

from src.model_promotion import promote_registered_model


def test_promotion_updates_real_mlflow_registry_aliases(tmp_path):
    client = MlflowClient(
        tracking_uri=f"sqlite:///{(tmp_path / 'promotion.db').as_posix()}"
    )
    experiment_id = client.create_experiment("promotion-integration")
    model_name = "TelcoChurnPromotionTest"
    client.create_registered_model(model_name)

    def register_accepted(score):
        run = client.create_run(experiment_id)
        client.log_metric(run.info.run_id, "validation_f1_score", score)
        client.set_tag(run.info.run_id, "model_acceptance_status", "ACCEPTED")
        version = client.create_model_version(
            model_name,
            source=f"runs:/{run.info.run_id}/model",
            run_id=run.info.run_id,
        )
        client.set_terminated(run.info.run_id, "FINISHED")
        return version

    first = register_accepted(0.60)
    first_result = promote_registered_model(client, model_name, first.version, "f1")
    assert first_result["status"] == "PROMOTED"

    weaker = register_accepted(0.55)
    weaker_result = promote_registered_model(client, model_name, weaker.version, "f1")
    assert weaker_result["status"] == "RETAINED"
    candidate = client.get_model_version_by_alias(model_name, "candidate")
    champion = client.get_model_version_by_alias(model_name, "champion")
    assert candidate.version == weaker.version
    assert champion.version == first.version
    assert client.get_run(weaker.run_id).data.tags["promotion_status"] == "RETAINED"

    better = register_accepted(0.70)
    better_result = promote_registered_model(client, model_name, better.version, "f1")
    assert better_result["status"] == "PROMOTED"
    champion = client.get_model_version_by_alias(model_name, "champion")
    assert champion.version == better.version
