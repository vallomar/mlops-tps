import os

import pytest
from fastapi.testclient import TestClient

from app import main
from src import stages

H = {"X-API-Key": os.environ["API_KEY"]}


@pytest.fixture(scope="module")
def data():
    df = stages.load_data()
    return df, stages.train_model(stages.prepare_data(df, .2, 42)[0], 1.0, 1000, 30)


@pytest.fixture
def client(data, monkeypatch):
    monkeypatch.setattr(main, "load_model", lambda: main.state.update(model=data[1], version="1", origin={"run_id": "abc"}))
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def ligne(data):
    return data[0].drop(columns="target").iloc[0].tolist()


def test_prediction_avec_cle(client, ligne):
    r = client.post("/predict", json={"features": ligne}, headers=H)
    assert r.status_code == 200 and r.json()["label"] == "malignant"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "mauvaise-cle"}, {"X-API-Key": ""}])
@pytest.mark.parametrize("method, path", [("post", "/predict"), ("get", "/model-info")])
def test_refus_sans_cle_valide(client, headers, method, path):
    assert getattr(client, method)(path, headers=headers).status_code == 401


def test_sante_et_metriques_publiques(client):
    assert client.get("/health").status_code == client.get("/metrics").status_code == 200


def test_entree_invalide(client):
    assert client.post("/predict", json={"features": [1]}, headers=H).status_code == 422


def test_origine_du_modele(client):
    assert client.get("/model-info", headers=H).json()["run_id"] == "abc"


def test_erreur_interne_sans_detail_technique(client, ligne, monkeypatch):
    monkeypatch.setitem(main.state, "model", object())
    r = client.post("/predict", json={"features": ligne}, headers=H)
    assert r.status_code == 500 and r.json() == {"detail": "Inference error"}
