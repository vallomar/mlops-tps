[← TP 1](../TP1-git-mlflow) · [Sommaire](../README.md) · [TP 3 →](../TP3-ml-ci-project)

# TP 2 — Transformer un notebook en pipeline ML reproductible (DVC)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![DVC](https://img.shields.io/badge/DVC-3.x-945DD6) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)

> **Module :** Data Engineering & MLOps — Master MLDS, FST, Université de Nouakchott (Séance 05)
> **Notebook commenté et exécuté :** [`TP2_notebook.ipynb`](TP2_notebook.ipynb)

## 1. Énoncé
> **Mission :** transformer une expérimentation ML réalisée dans un notebook en scripts Python exécutables et orchestrés :
> un script de préparation, un d'entraînement, un d'évaluation, et un fichier DVC pour orchestrer les étapes.
> Dataset Breast Cancer Wisconsin, régression logistique avec normalisation.
> **Test final obligatoire :** depuis un environnement propre, le projet s'installe et s'exécute avec `dvc repro`, sans exécuter de cellule à la main.

## 2. Livrables (correspondance avec le barème)
| Critère | Pts | Réalisation |
|---|---|---|
| Organisation | 4 | `src/`, `data/raw`, `data/processed`, `models/`, `reports/`, `params.yaml`, `dvc.yaml`, `requirements.txt`, `.gitignore` |
| Modularité | 4 | 3 scripts indépendants : `prepare.py`, `train.py`, `evaluate.py` |
| Pipeline DVC | 5 | `dvc.yaml` : 3 étapes avec `deps`, `params`, `outs`, `metrics` ; `dvc.lock` versionné |
| Reproductibilité | 4 | 3 expériences ci-dessous + test sur un clone propre + CI qui exécute `dvc repro` |
| Documentation | 3 | ce README + notebook |

## 3. Pipeline
```
prepare ──► train ──► evaluate
   │          │          └─ reports/metrics.json
   │          └─ models/model.joblib
   └─ data/raw/breast_cancer.csv, data/processed/{train,test}.csv
```
| Étape | Dépendances | Paramètres | Sorties |
|---|---|---|---|
| `prepare` | `src/prepare.py` | `prepare.test_size`, `prepare.random_state` | données brutes et préparées |
| `train` | `src/train.py`, `train.csv` | `train.C`, `train.max_iter`, `train.random_state` | `model.joblib` |
| `evaluate` | `src/evaluate.py`, `model.joblib`, `test.csv` | — | `metrics.json` |

## 4. Tests de reproductibilité (sorties réelles)
| Expérience | Commande | Étapes exécutées | Accuracy | F1 |
|---|---|---|---|---|
| 1 – exécution initiale | `dvc repro` | prepare, train, evaluate | 0.9825 | 0.9861 |
| 2 – relance sans changement | `dvc repro` | **aucune** (« Data and pipelines are up to date ») | 0.9825 | 0.9861 |
| 3 – `train.C = 0.1` | `dvc repro` | train, evaluate (**prepare ignorée**) | 0.9737 | 0.9793 |

```
$ dvc metrics diff
Path                  Metric     HEAD     workspace    Change
reports/metrics.json  accuracy   0.98246  0.97368      -0.00877
reports/metrics.json  f1_score   0.98611  0.97931      -0.0068
reports/metrics.json  precision  0.98611  0.9726       -0.01351
```
La configuration finale conserve **C = 1.0**.

![Étapes exécutées](figures/etapes_executees.png)

Revenir à C = 1.0 ne réentraîne rien : DVC retrouve le modèle dans son cache. Ces expériences se rejouent dans une copie du projet avec `python experiences.py` ([journal complet](proofs/experiences_dvc.txt)).

![Sortie réelle de dvc repro](figures/terminal_dvc_repro.png)

## 5. Question : pourquoi modifier `train.C` ne refait-il pas la préparation des données ?
DVC enregistre dans `dvc.lock` une empreinte (hash) de chaque dépendance, paramètre et sortie, **étape par étape**.
L'étape `prepare` ne dépend que de `src/prepare.py`, `prepare.test_size` et `prepare.random_state` : aucun n'a changé, ses sorties
restent valides et l'étape est sautée. Seule `train` déclare `train.C` ; elle est relancée, puis `evaluate`, dont la dépendance
`model.joblib` a changé. On ne recalcule que ce qui est impacté, et toutes les expériences utilisent **exactement les mêmes données**.

## 6. Reproduire (environnement propre)
```bash
git clone https://github.com/vallomar/mlops-tps.git
cd mlops-tps/TP2-ml-reproducible-pipeline
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
dvc repro
dvc dag
dvc metrics show
```
Ce test est aussi exécuté automatiquement à chaque push par le workflow GitHub Actions `TP2 - DVC reproducibility`.
