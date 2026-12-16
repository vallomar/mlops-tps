"""TP1 : entraîner un modèle de référence et tracer l'expérience avec MLflow.

Usage : python -m src.train [--C 0.5]
"""
import argparse
import random

import mlflow
import mlflow.sklearn
import numpy as np
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.data import load_data, split
from src.model import build_model


def main():
    cfg = yaml.safe_load(open("configs/config.yaml"))
    p = argparse.ArgumentParser()
    p.add_argument("--C", type=float, default=cfg["model"]["C"])
    p.add_argument("--max_iter", type=int, default=cfg["model"]["max_iter"])
    args = p.parse_args()

    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)

    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y, cfg["data"]["test_size"], seed)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    with mlflow.start_run(run_name=f"logreg_C={args.C}") as run:
        model = build_model(args.C, args.max_iter, seed)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1_score": f1_score(y_test, pred),
        }
        mlflow.log_params({"model_type": "LogisticRegression", "C": args.C,
                           "max_iter": args.max_iter, "test_size": cfg["data"]["test_size"],
                           "seed": seed, "n_train": len(X_train), "n_test": len(X_test)})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact("configs/config.yaml")
        mlflow.sklearn.log_model(model, "model")
        print("run_id:", run.info.run_id)
        print({k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
