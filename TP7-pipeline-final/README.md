[← TP 6](../TP6-monitoring-drift) · [Sommaire](../README.md)

# TP 7 : finaliser le pipeline automatisé

[![TP7](https://github.com/vallomar/mlops-tps/actions/workflows/tp7-pipeline.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp7-pipeline.yml)

> **Séance 10.** Construire et présenter une chaîne ML complète, de la préparation des données au déploiement et à la surveillance.
> [Notebook exécuté](TP7_notebook.ipynb) · [Rapport technique](docs/RAPPORT.md) · [Model card](docs/MODEL_CARD.md) · [Data card](docs/DATA_CARD.md) · [Sécurité](docs/SECURITE.md)

## Une commande

```bash
cd TP7-pipeline-final
pip install -r requirements-dev.txt
python run_pipeline.py            # tout le pipeline, API locale sur le port 8000
python run_pipeline.py --stop     # arrêter l'API
python demo.py                    # la démonstration des 4 scénarios
```

<details><summary>Avec Docker Compose (MLflow, API et Prometheus)</summary>

```bash
cp .env.example .env              # puis renseigner API_KEY
set -a; . ./.env; set +a
python run_pipeline.py --deploy compose
curl -H "X-API-Key: $API_KEY" http://localhost:8000/model-info
```
</details>

```mermaid
flowchart LR
    D[prepare<br/>+ contrôles qualité] --> T[train] --> E[evaluate] --> G{validation<br/>seuils + champion}
    G -->|refusé| X[arrêt, code 2]
    G -->|accepté| R[registre MLflow<br/>commit, md5, paramètres] --> P[déploiement<br/>FastAPI] --> S{smoke tests<br/>7 contrôles HTTP}
    S -->|OK| M[en production<br/>Prometheus + alertes]
    S -->|KO| B[rollback, code 3]
    B --> P
    subgraph DVC
    D
    T
    E
    end
```

## Démonstration

![Quatre scénarios](figures/scenarios_pipeline.png)

| Scénario | Ce qui se passe | En production |
|---|---|---|
| **A** Premier déploiement | tout passe | version 1 |
| **B** `C = 0,5` | aussi bon que le champion, promu | version 2 |
| **C** `C = 0,0001` | F1 = 0,79 : **refusé avant déploiement** | version 2 |
| **D** Modèle à 29 variables | F1 = 0,99 mais `/predict` répond 500 : **retour arrière automatique** | version 2 |

Le scénario D est le plus instructif : le modèle a d'excellentes métriques, et seul un test du **service déployé** révèle qu'il est inutilisable. Pendant ces quelques secondes, le mauvais modèle était en ligne ; voir les limites du [rapport](docs/RAPPORT.md#6-limites).

![Sortie réelle](figures/terminal_demo.png)

## D'où vient le modèle servi ?

`GET /model-info` répond à la question de traçabilité du cours ([exemple](proofs/model_info.json)) : version, run MLflow, commit Git, empreintes des données, paramètres.

![Registre MLflow](figures/mlflow_registry.png)

## Checklist de validation

| Pipeline ML | Preuve | Déploiement et sécurité | Preuve |
|---|---|---|---|
| ✅ Données versionnées | [`dvc.lock`](dvc.lock), md5 dans MLflow | ✅ API fonctionnelle | 7 smoke tests |
| ✅ Prétraitement reproductible | [`dvc.yaml`](dvc.yaml) | ✅ Image Docker construite | [journal CI](proofs/docker_github_actions.txt) |
| ✅ Entraînement fonctionnel | [`src/stages.py`](src/stages.py) | ✅ Configuration externalisée | [`.env.example`](.env.example) |
| ✅ Métriques enregistrées | [`reports/metrics.json`](reports/metrics.json) | ✅ Secrets protégés | [`tests/test_security.py`](tests/test_security.py) |
| ✅ Modèle versionné | registre MLflow | ✅ Logs et métriques actifs | `/metrics`, [`monitoring/`](monitoring) |
| ✅ Tests réussis | [28 tests](proofs/pytest.txt) | ✅ Documentation complète | [`docs/`](docs) |

## Fichiers

| | |
|---|---|
| [`run_pipeline.py`](run_pipeline.py) | orchestration, dans l'ordre de l'énoncé |
| [`src/stages.py`](src/stages.py) | `load_data`, `prepare_data`, `train_model`, `evaluate_model` |
| [`src/registry.py`](src/registry.py) | validation, `register_model`, provenance |
| [`src/deploy.py`](src/deploy.py) | `deploy`, `run_smoke_tests` |
| [`params.yaml`](params.yaml) | hyperparamètres et critères d'acceptation |

> Le **projet final** (diapos 21 à 24) est un travail distinct sur un sujet au choix. Cette chaîne peut lui servir de base : il suffit de remplacer `load_data`, `check_quality` et le modèle.
