# Data Engineering & MLOps — Travaux pratiques (TP 1 à TP 4)

[![TP3 - ML Tests](https://github.com/vallomar/mlops-tps/actions/workflows/tp3-ml-tests.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp3-ml-tests.yml)
[![TP2 - DVC reproducibility](https://github.com/vallomar/mlops-tps/actions/workflows/tp2-dvc-repro.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp2-dvc-repro.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![MLflow](https://img.shields.io/badge/MLflow-0194E2) ![DVC](https://img.shields.io/badge/DVC-945DD6)

**Master MLDS — Faculté des Sciences et Techniques, Université de Nouakchott**
**Module :** M2-IA-S3 — Data Engineering & MLOps — Enseignant : Dr. Cheikh Ahmed Telmoud
**Étudiant :** Omar — GitHub [`vallomar`](https://github.com/vallomar)

---

## Vue d'ensemble
Ces quatre TP construisent progressivement l'industrialisation d'un même cas d'étude :
**classification du cancer du sein (Breast Cancer Wisconsin, 569 × 30)** avec un pipeline `StandardScaler + LogisticRegression`.

```
TP1  Projet structuré + suivi des expériences (Git, MLflow Tracking)
 └─► TP2  Pipeline reproductible (scripts + DVC)
      └─► TP3  Tests automatisés et intégration continue (pytest, GitHub Actions)
           └─► TP4  Registre de modèles, validation et promotion (MLflow Model Registry)
```

| TP | Dossier | Thème | Résultat clé | Notebook |
|---|---|---|---|---|
| 1 | [`TP1-git-mlflow`](TP1-git-mlflow) | Git, structure de projet, MLflow Tracking | 3 runs comparés, baseline acc 0.9825 / F1 0.9861 | [TP1_notebook](TP1-git-mlflow/TP1_notebook.ipynb) |
| 2 | [`TP2-ml-reproducible-pipeline`](TP2-ml-reproducible-pipeline) | Notebook → pipeline DVC | `dvc repro` relançable, seules les étapes impactées sont réexécutées | [TP2_notebook](TP2-ml-reproducible-pipeline/TP2_notebook.ipynb) |
| 3 | [`TP3-ml-ci-project`](TP3-ml-ci-project) | pytest + GitHub Actions | 9 tests ; une régression (acc 0.66) est bloquée par la CI | [TP3_notebook](TP3-ml-ci-project/TP3_notebook.ipynb) |
| 4 | [`TP4-mlflow-registry-project`](TP4-mlflow-registry-project) | MLflow Model Registry | 3 versions, v2 rejetée, v3 `champion` | [TP4_notebook](TP4-mlflow-registry-project/TP4_notebook.ipynb) |

Chaque dossier contient :
- un **README** : énoncé, correspondance avec le barème, résultats, réponses aux questions ;
- un **notebook exécuté** qui déroule la démarche pas à pas, avec les sorties réelles ;
- le **code source** demandé par l'énoncé, exécutable en dehors du notebook.

## Intégration continue
| Workflow | Rôle |
|---|---|
| [`tp3-ml-tests.yml`](.github/workflows/tp3-ml-tests.yml) | TP 3 : `pytest -v` à chaque push ou PR vers `main` (tests bloquants) |
| [`tp2-dvc-repro.yml`](.github/workflows/tp2-dvc-repro.yml) | TP 2 : test final obligatoire, `dvc repro` sur une machine vierge et vérification que les métriques sont identiques |

## Installation
```bash
git clone https://github.com/vallomar/mlops-tps.git
cd mlops-tps/<dossier-du-TP>
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```
Chaque TP est autonome : il a son propre `requirements.txt` et ses instructions dans son README.

## Historique
L'historique Git de chaque TP a été conservé lors du regroupement (`git log -- TP2-ml-reproducible-pipeline`, etc.).

## Pile technique
Python · pandas · scikit-learn · MLflow (Tracking + Model Registry, backend SQLite) · DVC · pytest · GitHub Actions · Jupyter
