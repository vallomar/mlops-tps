# TP1 – Résultats (expériences MLflow)

Expérience : `TP1_Baseline_BreastCancer` — base `sqlite:///mlflow.db`

| Run ID | C | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| `4000c19e` | 1.0 | 0.9825 | 0.9861 | 0.9861 | 0.9861 |
| `8dd423c6` | 0.1 | 0.9737 | 0.9726 | 0.9861 | 0.9793 |
| `3d1065a9` | 10.0 | 0.9649 | 0.9722 | 0.9722 | 0.9722 |

**Meilleure configuration : C = 1.0** (F1 = 0.9861). Un C trop petit (0.1) sur-régularise, un C trop grand (10) sur-ajuste légèrement.

Chaque run contient : paramètres, métriques, `config.yaml` et le modèle sérialisé (`artifacts/model`).
Pour visualiser : `mlflow ui --backend-store-uri sqlite:///mlflow.db` puis http://127.0.0.1:5000
