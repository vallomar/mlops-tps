"""API d'inférence du TP 5, instrumentée : logs JSON, /metrics Prometheus, dérive des entrées."""
import os
import time
from pathlib import Path
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from mlflow import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import Response

from app import monitoring as mon

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "BreastCancerClassifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

REFERENCE = Path(os.getenv("REFERENCE_DATA", Path(__file__).parent / "reference.csv"))

logger = mon.setup_logging()
_ref = pd.read_csv(REFERENCE)
drift = mon.DriftMonitor(_ref.values, _ref.columns)

state = {"model": None, "version": None}


def load_model():
    """Charge le modèle désigné par l'alias. En cas d'échec le service reste debout et répond 503."""
    try:
        mlflow.set_tracking_uri(TRACKING_URI)
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
        state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
        state["version"] = str(version)
        logger.info("Modèle chargé : %s@%s (version %s)", MODEL_NAME, MODEL_ALIAS, version)
    except Exception:
        state.update(model=None, version=None)
        logger.exception("Chargement du modèle impossible")
    mon.MODEL_LOADED.set(state["model"] is not None)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Breast Cancer Inference API", version="1.0.0", lifespan=lifespan,
    description="TP 6, Data Engineering & MLOps. Modèle de démonstration : **pas un dispositif médical**.")


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:  # compte aussi les exceptions non gérées
        duration = time.perf_counter() - start
        # patron de route et non chemin brut : évite une série par URL inconnue (cardinalité)
        endpoint = getattr(request.scope.get("route"), "path", "autre")
        if endpoint != "/metrics":
            mon.REQUESTS.labels(request.method, endpoint, str(status)).inc()
            mon.LATENCY.labels(endpoint).observe(duration)
            logger.info("request", extra={"fields": {
                "method": request.method, "path": endpoint, "status": status, "latency_ms": round(duration * 1000, 2)}})


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class PredictionRequest(BaseModel):
    features: list[float] = Field(..., min_length=30, max_length=30,
                                  description="Les 30 mesures, dans l'ordre de sklearn.load_breast_cancer")
    model_config = ConfigDict(allow_inf_nan=False, json_schema_extra={"examples": [{"features": [
        17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589,
        153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622,
        0.6656, 0.7119, 0.2654, 0.4601, 0.1189]}]})


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability: float
    model_version: str


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(503, "Model not loaded")
    return {"status": "healthy", "model": MODEL_NAME, "alias": MODEL_ALIAS, "version": state["version"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if state["model"] is None:
        raise HTTPException(503, "Model unavailable")
    try:
        proba = state["model"].predict_proba(np.array([request.features]))[0]
    except Exception:
        logger.exception("Erreur d'inférence")
        raise HTTPException(500, "Inference error") from None
    prediction = int(proba.argmax())
    label = "malignant" if prediction == 0 else "benign"
    mon.PREDICTIONS.labels(label).inc()
    mon.CONFIDENCE.observe(float(proba.max()))
    drift.add(request.features)
    return PredictionResponse(prediction=prediction, label=label,
                              probability=float(proba.max()), model_version=state["version"])
