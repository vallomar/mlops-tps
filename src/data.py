"""Chargement et séparation des données (Breast Cancer Wisconsin)."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data():
    ds = load_breast_cancer(as_frame=True)
    return ds.data, ds.target


def split(X, y, test_size: float, seed: int):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
