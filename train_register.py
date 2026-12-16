# train_register.py — entraîne, trace et enregistre le modèle dans le registre MLflow
import argparse

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAME = "BreastCancerClassifier"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Model_Registry_Lab")

parser = argparse.ArgumentParser()
parser.add_argument("--C", type=float, default=1.0)
parser.add_argument("--max_iter", type=int, default=1000)
args = parser.parse_args()

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(C=args.C, max_iter=args.max_iter)),
])

with mlflow.start_run() as run:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("C", args.C)
    mlflow.log_param("max_iter", args.max_iter)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)
    mlflow.set_tag("dataset", "sklearn.load_breast_cancer (569x30)")

    mlflow.sklearn.log_model(sk_model=model, artifact_path="model")
    run_id = run.info.run_id

model_uri = f"runs:/{run_id}/model"
registered = mlflow.register_model(model_uri, MODEL_NAME)
print("Registered version:", registered.version)
print("Accuracy:", acc, "F1:", f1)
