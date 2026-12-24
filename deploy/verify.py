"""Run inside the built image against local Uvicorn or the Azure HTTPS endpoint."""

import json
import math
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import yaml
from gradio_client import Client


def verify_ui(base, example, result):
    with urlopen(base + "/ui", timeout=30) as response:
        if response.status != 200 or b"gradio-app" not in response.read():
            raise SystemExit("Missing Gradio page")
    client = Client(base + "/ui/", analytics_enabled=False, verbose=False)
    try:
        displayed, decision = client.predict(
            *example["data"][0], api_name="/predict_churn"
        )
    finally:
        client.close()
    expected = "at risk" if result["churn_prediction"] else "likely to stay"
    if displayed != f"{result['churn_probability']:.2%}" or expected not in decision:
        raise SystemExit("Gradio prediction differs from /predict")
    print("Gradio prediction verified:", displayed, decision)


def verify(base):
    model = Path("/app/model")
    meta = yaml.safe_load((model / "MLmodel").read_text())
    example = json.loads((model / "input_example.json").read_text())
    payload = dict(zip(example["columns"], example["data"][0], strict=True))
    if len(payload) != 19 or meta["metadata"]["decision_threshold"] != 0.10:
        raise SystemExit("Unexpected features or threshold")
    for _ in range(36):
        try:
            with urlopen(base + "/health", timeout=10) as response:
                health = json.load(response)
            if all(
                health.get(k) == v
                for k, v in {
                    "status": "ok",
                    "model_loaded": True,
                    "source": "local",
                    "model_uri": "model",
                    "run_id": meta["run_id"],
                    "model_id": meta["model_id"],
                }.items()
            ):
                break
        except OSError:
            pass
        time.sleep(5)
    else:
        raise SystemExit("Readiness or model identity failed")
    request = Request(
        base + "/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    reference = meta["metadata"]["reference_output"]
    probability = result["churn_probability"]
    if not (
        set(result) == {"churn_prediction", "churn_probability", "model_uri"}
        and result["model_uri"] == "model"
        and math.isclose(probability, reference["churn_probability"], abs_tol=1e-6)
        and result["churn_prediction"]
        == reference["churn_prediction"]
        == int(probability >= 0.10)
    ):
        raise SystemExit("Prediction differs from the MLflow reference")
    verify_ui(base, example, result)
    with urlopen(base + "/metrics", timeout=20) as response:
        lines = response.read().decode().splitlines()
    for metric in ("http_requests_total", "http_request_duration_seconds_bucket"):
        if not any(
            line.startswith(metric + "{") and 'handler="/predict"' in line
            for line in lines
        ):
            raise SystemExit("Missing prediction metric: " + metric)
    print(health["model_id"], health["run_id"], result)


if __name__ == "__main__":
    verify(sys.argv[1])
