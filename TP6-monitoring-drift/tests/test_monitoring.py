import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app import main, monitoring

X, y = load_breast_cancer(return_X_y=True)


@pytest.fixture
def client(monkeypatch):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    monkeypatch.setattr(main, "load_model", lambda: main.state.update(model=model, version="test"))
    with TestClient(main.app) as c:
        yield c


def val(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0


def test_metrics_expose_les_series_attendues(client):
    client.post("/predict", json={"features": X[0].tolist()})
    r = client.get("/metrics")
    assert r.status_code == 200
    for name in ("api_requests_total", "api_request_duration_seconds_bucket", "model_predictions_total",
                 "data_drift_feature_ratio", "model_loaded"):
        assert name in r.text


@pytest.mark.parametrize("body, status", [({"features": X[0].tolist()}, "200"), ({"features": [1]}, "422")])
def test_chaque_requete_est_comptee(client, body, status):
    lab = dict(method="POST", endpoint="/predict", status=status)
    before = val("api_requests_total", **lab)
    client.post("/predict", json=body)
    assert val("api_requests_total", **lab) == before + 1


def test_url_inconnue_ne_cree_pas_de_nouvelle_serie(client):
    client.get("/attaque/123")
    client.get("/attaque/456")
    assert "/attaque" not in client.get("/metrics").text


def test_logs_json():
    rec = logging.LogRecord("ml-api", logging.INFO, "", 0, "request", (), None)
    rec.fields = {"status": 200, "latency_ms": 1.2}
    out = json.loads(monitoring.JsonFormatter().format(rec))
    assert out["status"] == 200 and out["level"] == "INFO" and "ts" in out


def moniteur(donnees):
    ref = np.random.default_rng(0).normal(size=(1000, 5))
    m = monitoring.DriftMonitor(ref, list("abcde"))
    for r in donnees:
        m.add(r)
    return m.ratio


def test_pas_de_derive_sur_donnees_identiques():
    assert moniteur(np.random.default_rng(1).normal(size=(200, 5))) == 0


def test_derive_detectee():
    assert moniteur(np.random.default_rng(1).normal(loc=1.0, size=(200, 5))) == 1
