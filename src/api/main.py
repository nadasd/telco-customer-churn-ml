import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from prometheus_fastapi_instrumentator import Instrumentator

from src.api.schemas import CustomerInput, PredictionResponse
from src.api.service import get_model_uri, load_serving_model, predict_customer


def warm_model() -> None:
    model = load_serving_model(get_model_uri()).model
    if model.input_example is not None:
        model.predict(model.input_example)
    logging.getLogger("uvicorn.error").info(
        "Worker %s initialized MLflow model %s", os.getpid(), model.model_id
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm each worker's model before Uvicorn starts serving requests."""
    warm_model()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Telco Customer Churn API",
    version="1.0.0",
    description="API de prédiction du risque de résiliation client.",
)
# Prometheus instrumentation
Instrumentator().instrument(
    app,
    latency_lowr_buckets=(
        0.1,
        0.25,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        5.0,
        7.5,
        10.0,
    ),
).expose(
    app,
    endpoint="/metrics",
    include_in_schema=False,
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Telco Customer Churn API",
        "documentation": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str | bool | None]:
    uri = get_model_uri()
    try:
        loaded = load_serving_model(uri)
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le modèle n'est pas disponible.",
        ) from error

    return {
        "status": "ok",
        "model_loaded": True,
        "model_uri": uri,
        "source": loaded.source,
        "registered_model_name": loaded.registered_model_name,
        "registered_model_version": loaded.registered_model_version,
        "run_id": loaded.model.metadata.run_id,
        "model_id": loaded.model.model_id,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput) -> PredictionResponse:
    try:
        prediction = predict_customer(customer)
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="La prédiction est temporairement indisponible.",
        ) from error

    return PredictionResponse(
        **prediction,
        model_uri=get_model_uri(),
    )
