[← Cours 3](../Cours3-qualite-donnees) · [Sommaire](../README.md) · [TP 2 →](../TP2-ml-reproducible-pipeline)

# TP 1 — Dépôt Git, structuration d'un projet ML et suivi MLflow

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange) ![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2)

> **Module :** Data Engineering & MLOps — Master MLDS, FST, Université de Nouakchott (Semaine 4)
> **Notebook commenté et exécuté :** [`TP1_notebook.ipynb`](TP1_notebook.ipynb)

## 1. Énoncé
> Créer un dépôt Git, structurer un projet ML, entraîner un modèle de référence et enregistrer les expériences avec MLflow.
> **Livrable :** dépôt exécutable et première expérience traçable.

## 2. Solution en bref
| Exigence | Réalisation |
|---|---|
| Dépôt Git | historique de commits du TP (`git log -- TP1-git-mlflow`) |
| Projet structuré | `configs/` (paramètres), `src/data.py`, `src/model.py`, `src/train.py` |
| Reproductibilité | graine fixée (`seed: 42`), split stratifié, `requirements.txt` |
| Modèle de référence | `StandardScaler` + `LogisticRegression` sur Breast Cancer Wisconsin (569 × 30) |
| Traçabilité MLflow | params, 4 métriques, config, modèle sérialisé et commit Git enregistrés pour chaque run |
| Comparaison | 3 expériences (C = 0.1 / 1.0 / 10) |

```
TP1-git-mlflow/
├── configs/config.yaml   # hyperparamètres, graine, configuration MLflow
├── src/data.py           # chargement + split stratifié
├── src/model.py          # pipeline de modélisation
├── src/train.py          # entraînement + journalisation MLflow (CLI : --C, --max_iter)
├── mlflow.db, mlruns/    # tracking store (preuve d'exécution, consultable avec mlflow ui)
├── RESULTS.md            # tableau des runs
└── TP1_notebook.ipynb    # démarche complète, commentée et exécutée
```

## 3. Résultats
| C | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.1 | 0.9737 | 0.9726 | 0.9861 | 0.9793 |
| **1.0** | **0.9825** | **0.9861** | **0.9861** | **0.9861** |
| 10 | 0.9649 | 0.9722 | 0.9722 | 0.9722 |

**C = 1.0 est retenu comme baseline** : 1 seule erreur par classe sur 114 patients de test.

![Runs MLflow](figures/mlflow_runs.png)

### Le choix de C tient-il sans regarder le jeu de test ?
Comparer des réglages sur le jeu de test est optimiste. La validation croisée, faite **uniquement sur l'entraînement**, donne le même verdict :

![Courbe de validation](figures/courbe_validation_C.png)

Le maximum est en fait atteint vers C = 0,3 (F1 = 0,984 ± 0,007) et C = 1 est à 0,981, donc dans la marge d'erreur : garder la valeur par défaut est défendable. En dessous de 0,01, le modèle sous-apprend ; au-dessus de 10, il sur-apprend.

![Évaluation sur le test](figures/evaluation_test.png)

| ![Courbe d'apprentissage](figures/courbe_apprentissage.png) | ![Coefficients](figures/coefficients.png) |
|---|---|
| Le score plafonne : plus de données aideraient peu | Des valeurs « worst » élevées orientent vers « maligne » |

Figures : `python make_figures.py`

## 4. Reproduire
```bash
cd TP1-git-mlflow
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
python -m src.train                         # C = 1.0 (config)
python -m src.train --C 0.1
python -m src.train --C 10
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

## 5. Choix techniques
- **Code dans des modules, pas dans le notebook** : le notebook orchestre et présente, le code est réutilisable et testable.
- **Configuration externe** : changer une expérience ne demande aucune modification du code.
- **MLflow (backend SQLite)** : léger, local, et compatible avec le Model Registry utilisé au TP 4.
