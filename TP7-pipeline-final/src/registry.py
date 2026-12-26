"""Registre MLflow : validation, enregistrement traçable, promotion et retour arrière."""
import subprocess

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

NAME, ALIAS = "BreastCancerClassifier", "champion"


def champion(client):
    """(version, f1) du modèle en production, ou (None, None)."""
    try:
        mv = client.get_model_version_by_alias(NAME, ALIAS)
        return str(mv.version), client.get_run(mv.run_id).data.metrics["f1"]
    except MlflowException:
        return None, None


def gate(metrics, rules, champion_f1=None):
    """Liste des raisons de refus ; vide = modèle accepté."""
    why = []
    if metrics["f1"] < rules["min_f1"]:
        why.append(f"F1 {metrics['f1']:.4f} < {rules['min_f1']}")
    if metrics["accuracy"] < rules["min_accuracy"]:
        why.append(f"accuracy {metrics['accuracy']:.4f} < {rules['min_accuracy']}")
    if champion_f1 is not None and metrics["f1"] < champion_f1 - rules["max_regression"]:
        why.append(f"F1 {metrics['f1']:.4f} en recul face au champion ({champion_f1:.4f})")
    return why


def provenance():
    """Commit Git du code et empreintes DVC des données : de quoi reproduire la version."""
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    lock = yaml.safe_load(open("dvc.lock"))["stages"]
    md5 = {o["path"]: o["md5"] for o in lock["prepare"]["outs"]}
    return {"git_commit": git("rev-parse", "HEAD") or "inconnu",
            "git_dirty": str(bool(git("status", "--porcelain", "--", "src", "app", "params.yaml"))).lower(),
            "data_train_md5": md5["data/train.csv"], "data_test_md5": md5["data/test.csv"]}


def register_model(metrics, params):
    mlflow.set_experiment("TP7_Pipeline_Final")
    model, tags = joblib.load("models/model.joblib"), provenance()
    with mlflow.start_run(run_name=f"C={params['train']['C']}"):
        mlflow.log_params({f"{s}.{k}": v for s, d in params.items() for k, v in d.items()})
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        for f in ("params.yaml", "dvc.lock", "reports/metrics.json", "reports/data_quality.json"):
            mlflow.log_artifact(f)
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=NAME,
                                        input_example=np.zeros((1, params["train"]["n_features"])))
    client, v = MlflowClient(), info.registered_model_version
    for k, t in {**tags, "C": params["train"]["C"], "f1": f"{metrics['f1']:.4f}"}.items():
        client.set_model_version_tag(NAME, v, k, str(t))
    return str(v)
