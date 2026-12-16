# src/train.py — entraîne et sauvegarde le modèle
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score

from src.model import build_model, get_data_split


def train_and_evaluate():
    X_train, X_test, y_train, y_test = get_data_split()
    model = build_model()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, {"accuracy": accuracy_score(y_test, pred), "f1_score": f1_score(y_test, pred)}


if __name__ == "__main__":
    model, metrics = train_and_evaluate()
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/model.joblib")
    print(metrics)
