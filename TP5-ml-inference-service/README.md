[← TP 4](../TP4-mlflow-registry-project) · [Sommaire](../README.md) · [TP 6 →](../TP6-monitoring-drift)

# TP 5 : exposer et conteneuriser un modèle ML

[![TP5](https://github.com/vallomar/mlops-tps/actions/workflows/tp5-docker.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp5-docker.yml)

> **Séance 08.** Développer un service REST qui utilise le modèle `BreastCancerClassifier` du registre MLflow, puis le déployer avec Docker Compose.
> Notebook exécuté : [`TP5_notebook.ipynb`](TP5_notebook.ipynb)

## Lancer le service

```bash
cd TP5-ml-inference-service
cp .env.example .env                # facultatif : ports, nom et alias du modèle
docker compose up --build -d --wait api
curl http://localhost:8000/health   # documentation interactive : http://localhost:8000/docs
```

<details><summary>Sans Docker (trois terminaux)</summary>

```bash
pip install -r requirements-dev.txt
mlflow server --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
python scripts/register_model.py && uvicorn app.main:app --port 8000
python scripts/check_service.py
```
</details>

## Architecture

```mermaid
flowchart LR
    C[Client / Swagger] -->|HTTP :8000| A[api<br/>FastAPI]
    A -->|charge l’alias champion| M[mlflow :5000<br/>registre + artefacts]
    R[register<br/>tâche unique] -->|entraîne, valide, enregistre| M
    M --- V[(volumes<br/>mlflow_db, mlflow_artifacts)]
```

Le service `register` répond au point « Important pour le TP » : le modèle est enregistré dans **le serveur que l'API interroge**. Il ne fait rien si un champion existe déjà.

## Preuves

**Une prédiction depuis Swagger**, avec les valeurs de l'énoncé :

![Prédiction dans Swagger](figures/swagger_predict.png)

**Vérifications HTTP et latence** (journaux : [local](proofs/verification_locale.txt), [Docker sur GitHub](proofs/docker_github_actions.txt)) :

![Vérifications](figures/terminal_verification.png)

| Vérification | Attendu | Obtenu |
|---|---|---|
| Disponibilité `/health`, documentation `/docs` | 200 | 200 |
| 30 valeurs numériques | 200 | 200, `malignant` |
| Liste trop courte, type incorrect | 422 | 422 |
| Aucun modèle chargé | 503 | 503 |
| Persistance : `down` puis `up` | modèle conservé | « existe déjà (version 1) » |

| ![Swagger](figures/swagger.png) | ![Registre MLflow](figures/mlflow_registry.png) |
|---|---|
| Documentation interactive | Alias `champion` dans le registre |

## Latence

![Distribution des latences](figures/latence_cdf.png)
![Latence et débit](figures/latence_debit.png)

500 requêtes par configuration, service lancé localement sur 2 cœurs. Au-delà de 4 clients, le débit ne progresse plus : les requêtes attendent leur tour. Le remède serait d'ajouter des processus `uvicorn`, pas d'accélérer le modèle.

## Question d'analyse

*Quelles différences entre l'exécution dans un notebook et l'utilisation à travers une API conteneurisée ?*

| | Notebook | API conteneurisée |
|---|---|---|
| Latence médiane | environ 0,3 ms (appel direct) | 2,3 ms à 1 client, 22 ms à 16 clients |
| Entrées | supposées correctes | validées, erreurs 422 explicites |
| Environnement | celui de la machine | figé dans l'image |
| Version du modèle | variable en mémoire | alias du registre, renvoyée dans chaque réponse |
| Panne | on relance la cellule | 503, redémarrage automatique |
| Utilisateurs | un seul | plusieurs, en parallèle |

## Écarts volontaires avec le code du cours

- **`mlflow.sklearn.load_model` au lieu de `mlflow.pyfunc.load_model`** : le modèle `pyfunc` n'expose pas `predict_proba`, dont l'énoncé a besoin.
- **Pas d'exception au démarrage si le modèle manque** : elle arrêterait l'API, qui ne pourrait plus répondre le 503 demandé par le tableau de tests.
- **`lifespan` au lieu de `@app.on_event`**, déprécié par FastAPI.
- **Les erreurs 500 ne renvoient pas `str(exc)`** : le détail reste dans les journaux.
- **Python 3.13 au lieu de 3.11** : les versions de NumPy et pandas figées ici l'exigent.

## Barème

| Critère | Points | Où |
|---|---|---|
| API FastAPI fonctionnelle | 4 | [`app/main.py`](app/main.py) |
| Chargement du modèle MLflow | 3 | `load_model()`, [`scripts/register_model.py`](scripts/register_model.py) |
| Validation et gestion des erreurs | 2 | `PredictionRequest`, [`tests/test_api.py`](tests/test_api.py) |
| Dockerfile et image | 3 | [`Dockerfile`](Dockerfile) (utilisateur non root, healthcheck) |
| Docker Compose | 3 | [`compose.yaml`](compose.yaml) |
| Tests et disponibilité | 2 | 9 tests, [`scripts/check_service.py`](scripts/check_service.py) |
| Documentation et reproductibilité | 3 | ce README, versions figées, CI |

> Modèle de démonstration : ce n'est pas un dispositif médical.
