# tests/test_data.py — tests sur les données
import numpy as np

from src.model import load_data, get_data_split


def test_data_shape():
    X, y = load_data()
    assert X.shape[0] == len(y) == 569
    assert X.shape[1] == 30


def test_no_missing_values():
    X, y = load_data()
    assert not np.isnan(X).any()
    assert not np.isnan(y).any()


def test_binary_target():
    _, y = load_data()
    assert set(np.unique(y)) == {0, 1}


def test_split_is_stratified_and_disjoint():
    X_train, X_test, y_train, y_test = get_data_split()
    assert len(X_train) + len(X_test) == 569
    assert abs(y_train.mean() - y_test.mean()) < 0.02
