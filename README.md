# TP 1 – Dépôt Git, structure d'un projet ML et suivi MLflow

**Objectif :** créer un dépôt Git, structurer un projet ML, entraîner un modèle de référence
(régression logistique sur Breast Cancer Wisconsin) et enregistrer les expériences avec MLflow.

## Structure
```
TP1-git-mlflow/
├── configs/config.yaml   # paramètres + graine aléatoire + config MLflow
├── src/data.py           # chargement / séparation stratifiée
├── src/model.py          # pipeline StandardScaler + LogisticRegression
├── src/train.py          # entraînement + log MLflow (params, métriques, artefacts, modèle)
├── requirements.txt
└── .gitignore
```

## Exécution
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
python -m src.train              # expérience 1 (C = 1.0)
python -m src.train --C 0.1      # expérience 2
python -m src.train --C 10       # expérience 3
mlflow ui --backend-store-uri sqlite:///mlflow.db   # comparer les runs
```

## Bonnes pratiques appliquées
- Paramètres séparés du code (`configs/config.yaml`), graine fixée (`seed: 42`), split stratifié.
- Chaque run trace : paramètres, 4 métriques, fichier de config, modèle sérialisé.
- Dépendances listées dans `requirements.txt`, artefacts locaux exclus de Git.

## Résultats
Voir `RESULTS.md` (généré lors de l'exécution).
