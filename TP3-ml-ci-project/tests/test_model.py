# tests/test_model.py — tests sur le modèle et les prédictions
import numpy as np

from src.model import build_model, get_data_split, load_data


def test_data_shape():
    X, y = load_data()
    assert X.shape[0] == len(y)
    assert X.shape[1] == 30


def test_training_and_predictions():
    X_train, X_test, y_train, y_test = get_data_split()
    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    assert len(predictions) == len(y_test)
    assert set(predictions).issubset({0, 1})
    assert np.isfinite(predictions).all()


def test_probabilities_are_valid():
    X_train, X_test, y_train, _ = get_data_split()
    model = build_model().fit(X_train, y_train)
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_training_is_deterministic():
    X_train, X_test, y_train, _ = get_data_split()
    p1 = build_model().fit(X_train, y_train).predict(X_test)
    p2 = build_model().fit(X_train, y_train).predict(X_test)
    assert (p1 == p2).all()
