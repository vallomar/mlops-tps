# src/model.py
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

MIN_ACCURACY = 0.90
MIN_F1 = 0.90


def load_data():
    dataset = load_breast_cancer()
    return dataset.data, dataset.target


def build_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=0.0001, max_iter=1000, random_state=42)),
    ])


def get_data_split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
