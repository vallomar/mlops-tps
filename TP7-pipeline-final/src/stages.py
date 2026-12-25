"""Étapes reproductibles, orchestrées par DVC : prepare -> train -> evaluate.

Usage : python -m src.stages prepare|train|evaluate   (normalement appelé par `dvc repro`)
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def params():
    return yaml.safe_load(Path("params.yaml").read_text())


def dump(path, obj):
    Path(path).parent.mkdir(exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def load_data():
    return load_breast_cancer(as_frame=True).frame


def check_quality(df):
    """Contrôles bloquants. Retourne {contrôle: bool}."""
    X = df.drop(columns="target", errors="ignore")
    return {
        "schéma : 30 variables + cible": df.shape[1] == 31 and "target" in df,
        "types numériques": all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes),
        "aucune valeur manquante": not df.isna().any().any(),
        "aucun doublon": not df.duplicated().any(),
        "aucune mesure négative": bool((X.select_dtypes("number") >= 0).all().all()),
        "cible binaire": set(df.get("target", [])) == {0, 1},
        "au moins 100 lignes": len(df) >= 100,
    }


def prepare_data(df, test_size, seed):
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=df.target)


def train_model(train, C, max_iter, n_features):
    X = train.drop(columns="target").iloc[:, :n_features]
    model = Pipeline([("scaler", StandardScaler()),
                      ("classifier", LogisticRegression(C=C, max_iter=max_iter, random_state=42))])
    return model.fit(X.values, train.target)


def evaluate_model(model, test, n_features):
    X, y = test.drop(columns="target").iloc[:, :n_features].values, test.target
    p = model.predict(X)
    return {"accuracy": accuracy_score(y, p), "f1": f1_score(y, p), "precision": precision_score(y, p),
            "recall": recall_score(y, p), "roc_auc": roc_auc_score(y, model.predict_proba(X)[:, 1])}


def main(stage):
    p = params()
    if stage == "prepare":
        df = load_data()
        checks = check_quality(df)
        dump("reports/data_quality.json", checks)
        if not all(checks.values()):
            raise SystemExit(f"Données refusées : {[k for k, ok in checks.items() if not ok]}")
        Path("data").mkdir(exist_ok=True)
        train, test = prepare_data(df, p["data"]["test_size"], p["data"]["seed"])
        for name, d in (("raw", df), ("train", train), ("test", test)):
            d.to_csv(f"data/{name}.csv", index=False)
        print(f"Qualité : {len(checks)}/{len(checks)} contrôles OK ; train={len(train)} test={len(test)}")
    elif stage == "train":
        Path("models").mkdir(exist_ok=True)
        joblib.dump(train_model(pd.read_csv("data/train.csv"), **p["train"]), "models/model.joblib")
        print("Entraînement :", p["train"])
    elif stage == "evaluate":
        m = evaluate_model(joblib.load("models/model.joblib"), pd.read_csv("data/test.csv"), p["train"]["n_features"])
        dump("reports/metrics.json", m)
        print({k: round(v, 4) for k, v in m.items()})
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
