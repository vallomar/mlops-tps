# TP1 – Résultats (expériences MLflow)

Expérience : `TP1_Baseline_BreastCancer` — base `sqlite:///mlflow.db`

| Run ID | C | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| `4d1589ce` | 1.0 | 0.9825 | 0.9861 | 0.9861 | 0.9861 |
| `985a4563` | 0.1 | 0.9737 | 0.9726 | 0.9861 | 0.9793 |
| `976201bf` | 10.0 | 0.9649 | 0.9722 | 0.9722 | 0.9722 |

**Meilleure configuration : C = 1.0** (F1 = 0.9861). C = 0.1 sur-régularise, C = 10 sur-ajuste légèrement.

Pour visualiser : `mlflow ui --backend-store-uri sqlite:///mlflow.db` puis http://127.0.0.1:5000
