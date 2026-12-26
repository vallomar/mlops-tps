# Data Engineering & MLOps : travaux pratiques

[![TP2](https://github.com/vallomar/mlops-tps/actions/workflows/tp2-dvc-repro.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp2-dvc-repro.yml)
[![TP3](https://github.com/vallomar/mlops-tps/actions/workflows/tp3-ml-tests.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp3-ml-tests.yml)
[![TP5](https://github.com/vallomar/mlops-tps/actions/workflows/tp5-docker.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp5-docker.yml)
[![TP6](https://github.com/vallomar/mlops-tps/actions/workflows/tp6-monitoring.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp6-monitoring.yml)
[![TP7](https://github.com/vallomar/mlops-tps/actions/workflows/tp7-pipeline.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp7-pipeline.yml)

**Omar Med Vall** (C22452) · Master MLDS, Faculté des Sciences et Techniques, Université de Nouakchott · 2026-2027
Module M2-IA-S3, Dr. Cheikh Ahmed Telmoud

Sept TP, un fil rouge : partir d'un modèle qui marche dans un notebook et arriver à un service **testé, déployé, surveillé et réversible**.

```mermaid
flowchart LR
    T1["<b>TP 1</b><br/>Git, MLflow"] --> T2["<b>TP 2</b><br/>DVC"] --> T3["<b>TP 3</b><br/>Tests, CI"] --> T4["<b>TP 4</b><br/>Registre"] --> T5["<b>TP 5</b><br/>API, Docker"] --> T6["<b>TP 6</b><br/>Monitoring"] --> T7["<b>TP 7</b><br/>Pipeline complet"]
```

## Choisir un TP

| | TP | Ce qu'il démontre | Notebook |
|:-:|---|---|:-:|
| **1** | [**Projet structuré et suivi MLflow**](TP1-git-mlflow) | 3 expériences tracées et comparées, F1 = 0,986 | [ouvrir](TP1-git-mlflow/TP1_notebook.ipynb) |
| **2** | [**Du notebook au pipeline DVC**](TP2-ml-reproducible-pipeline) | `dvc repro` ne recalcule que ce qui a changé | [ouvrir](TP2-ml-reproducible-pipeline/TP2_notebook.ipynb) |
| **3** | [**Tests et intégration continue**](TP3-ml-ci-project) | 5 fautes injectées, 5 arrêtées par les tests | [ouvrir](TP3-ml-ci-project/TP3_notebook.ipynb) |
| **4** | [**Registre et promotion de modèles**](TP4-mlflow-registry-project) | une version dégradée est refusée, l'alias ne bouge pas | [ouvrir](TP4-mlflow-registry-project/TP4_notebook.ipynb) |
| **5** | [**API FastAPI et Docker**](TP5-ml-inference-service) | service conteneurisé, latence médiane de 2,3 ms | [ouvrir](TP5-ml-inference-service/TP5_notebook.ipynb) |
| **6** | [**Monitoring et dérive**](TP6-monitoring-drift) | 3 incidents provoqués, 3 alertes Prometheus | [ouvrir](TP6-monitoring-drift/TP6_notebook.ipynb) |
| **7** | [**Pipeline final automatisé**](TP7-pipeline-final) | une commande, 4 scénarios, retour arrière automatique | [ouvrir](TP7-pipeline-final/TP7_notebook.ipynb) |

**Livrables des cours sans TP :** [Cours 2, conception d'un pipeline de données](Cours2-conception-pipeline-donnees) · [Cours 3, plan de contrôle qualité](Cours3-qualite-donnees)

## Aperçu

<table>
<tr>
<td width="50%"><a href="TP1-git-mlflow"><img src="TP1-git-mlflow/figures/courbe_validation_C.png" alt="Courbe de validation"></a><br/><b>TP 1.</b> Choix de C par validation croisée</td>
<td width="50%"><a href="TP2-ml-reproducible-pipeline"><img src="TP2-ml-reproducible-pipeline/figures/etapes_executees.png" alt="Étapes DVC"></a><br/><b>TP 2.</b> Étapes réellement exécutées par DVC</td>
</tr>
<tr>
<td><a href="TP3-ml-ci-project"><img src="TP3-ml-ci-project/figures/matrice_fautes_tests.png" alt="Fautes et tests"></a><br/><b>TP 3.</b> Quel test attrape quelle faute ?</td>
<td><a href="TP4-mlflow-registry-project"><img src="TP4-mlflow-registry-project/figures/versions_validation.png" alt="Versions"></a><br/><b>TP 4.</b> Versions acceptées et refusées</td>
</tr>
<tr>
<td><a href="TP5-ml-inference-service"><img src="TP5-ml-inference-service/figures/latence_cdf.png" alt="Latence"></a><br/><b>TP 5.</b> Latence de l'API selon la charge</td>
<td><a href="TP6-monitoring-drift"><img src="TP6-monitoring-drift/figures/derive_vs_performance.png" alt="Dérive"></a><br/><b>TP 6.</b> Dérive des données et performance</td>
</tr>
</table>

<a href="TP7-pipeline-final"><img src="TP7-pipeline-final/figures/scenarios_pipeline.png" alt="Scénarios du pipeline final"></a>

**TP 7.** Quatre exécutions du pipeline final : succès, amélioration, modèle refusé, déploiement annulé.

## Lancer un TP

```bash
git clone https://github.com/vallomar/mlops-tps.git
cd mlops-tps/TP7-pipeline-final          # ou un autre dossier
python -m venv .venv
source .venv/bin/activate                # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt      # TP 1 à 4 : requirements.txt
```

Chaque TP est autonome. Les TP 5 à 7 demandent Python 3.13 (ou seulement Docker). La commande à lancer est en tête de chaque README.

## Comment vérifier

- **Dans chaque dossier :** `figures/` (courbes et captures), `proofs/` (journaux bruts), un script qui régénère les figures.
- **Sur GitHub :** la CI reconstruit les images Docker, lance les services et refuse un modèle dégradé. Extraits : [TP 5](TP5-ml-inference-service/proofs/docker_github_actions.txt), [TP 6](TP6-monitoring-drift/proofs/docker_github_actions.txt), [TP 7](TP7-pipeline-final/proofs/docker_github_actions.txt).
- **Images de terminal :** ce sont des rendus des journaux de `proofs/`, produits par [`tools/terminal.py`](tools/terminal.py).

**Données.** Les TP utilisent Breast Cancer Wisconsin, imposé par les énoncés. Les données météo du cours 2 et du TP 6 sont simulées.

**Outils.** Python, scikit-learn, MLflow, DVC, pytest, GitHub Actions, FastAPI, Docker Compose, Prometheus, Grafana, Evidently AI.
