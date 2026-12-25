"""Les 5 cas du cours (diapo « Tester une API d'inférence »), sans serveur MLflow externe."""
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app import main

X, y = load_breast_cancer(return_X_y=True)


@pytest.fixture
def client(monkeypatch):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    monkeypatch.setattr(main, "load_model", lambda: main.state.update(model=model, version="test"))
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def client_sans_modele(monkeypatch):
    monkeypatch.setattr(main, "load_model", lambda: main.state.update(model=None, version=None))
    with TestClient(main.app) as c:
        yield c


def test_health_200(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "healthy"


@pytest.mark.parametrize("i, label", [(0, "malignant"), (19, "benign")])
def test_requete_valide_200(client, i, label):
    r = client.post("/predict", json={"features": X[i].tolist()})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == label and 0.5 <= body["probability"] <= 1


def test_entree_incomplete_422(client):
    assert client.post("/predict", json={"features": X[0][:5].tolist()}).status_code == 422


def test_entree_trop_longue_422(client):
    assert client.post("/predict", json={"features": [1.0] * 31}).status_code == 422


def test_type_incorrect_422(client):
    assert client.post("/predict", json={"features": ["abc"] * 30}).status_code == 422


def test_champ_manquant_422(client):
    assert client.post("/predict", json={}).status_code == 422


def test_modele_indisponible_503(client_sans_modele):
    assert client_sans_modele.get("/health").status_code == 503
    assert client_sans_modele.post("/predict", json={"features": X[0].tolist()}).status_code == 503


def test_registre_injoignable_ne_tue_pas_le_service(monkeypatch):
    monkeypatch.setattr(main, "TRACKING_URI", "sqlite:////chemin/inexistant/mlflow.db")
    main.load_model()
    assert main.state["model"] is None
