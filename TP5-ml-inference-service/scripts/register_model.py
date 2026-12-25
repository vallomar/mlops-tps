"""Entraîne, valide puis enregistre le modèle dans LE serveur MLflow interrogé par l'API.

Idempotent : si l'alias champion existe déjà, rien n'est réentraîné (sauf --force).
"""
import argparse
import os

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = os.getenv("MODEL_NAME", "BreastCancerClassifier")
ALIAS = os.getenv("MODEL_ALIAS", "champion")
MIN_SCORE = 0.90

ap = argparse.ArgumentParser()
ap.add_argument("--C", type=float, default=1.0)
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
client = MlflowClient()

if not args.force:
    try:
        v = client.get_model_version_by_alias(NAME, ALIAS).version
        print(f"{NAME}@{ALIAS} existe déjà (version {v}) : rien à faire.")
        raise SystemExit(0)
    except MlflowException:
        pass

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = Pipeline([("scaler", StandardScaler()),
                  ("classifier", LogisticRegression(C=args.C, max_iter=1000, random_state=42))]).fit(Xtr, ytr)
pred = model.predict(Xte)
acc, f1 = accuracy_score(yte, pred), f1_score(yte, pred)

mlflow.set_experiment("TP5_Inference_Service")
with mlflow.start_run(run_name=f"logreg_C={args.C}"):
    mlflow.log_params({"model_type": "LogisticRegression", "C": args.C, "test_size": 0.2, "seed": 42})
    mlflow.log_metrics({"accuracy": acc, "f1_score": f1})
    info = mlflow.sklearn.log_model(model, name="model", input_example=Xtr[:2], registered_model_name=NAME)

version = info.registered_model_version
print(f"Version {version} enregistrée : accuracy={acc:.4f} f1={f1:.4f}")
if min(acc, f1) < MIN_SCORE:
    raise SystemExit("Validation KO : alias champion non modifié.")
client.set_registered_model_alias(NAME, ALIAS, version)
print(f"Validation OK : alias {ALIAS} -> version {version}")
