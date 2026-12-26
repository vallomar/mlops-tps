[← TP 5](../TP5-ml-inference-service) · [Sommaire](../README.md) · [TP 7 →](../TP7-pipeline-final)

# TP 6 : instrumenter l'API et simuler une dérive des données

[![TP6](https://github.com/vallomar/mlops-tps/actions/workflows/tp6-monitoring.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp6-monitoring.yml)

> **Séance 09.** Étendre le service FastAPI pour collecter des indicateurs techniques et détecter un changement dans les données d'entrée.
> Notebook exécuté : [`TP6_notebook.ipynb`](TP6_notebook.ipynb)

## Lancer

```bash
cd TP6-monitoring-drift
cp .env.example .env                     # changer GRAFANA_ADMIN_PASSWORD
docker compose up --build -d --wait mlflow api prometheus grafana
pip install -r requirements-dev.txt
python scripts/traffic.py normal:90 drift:100 invalid:90 normal:70
```
Prometheus : http://localhost:9090/alerts · Grafana : http://localhost:3000/d/tp6-ml-api

Partie statistique seule, sans Docker : `python -m drift.simulate && python -m drift.detect`

## 1. Le service surveillé en conditions réelles

Sept minutes de trafic réel vers l'API, mesurées par Prometheus. Chaque incident provoqué déclenche la bonne alerte, et elle s'éteint quand la cause disparaît.

![Scénario de monitoring](figures/scenario_monitoring.png)

![Alerte dans Prometheus](figures/prometheus_alertes.png)

Pendant la dérive, l'API répond toujours 200 et vite. Une surveillance limitée à la latence et aux erreurs n'aurait **rien vu**, alors que les prédictions « malignant » ont doublé.

## 2. Détecter la dérive

![Distributions et statistique KS](figures/derive_distributions.png)

| Variable | Moyenne référence | Moyenne production | KS | p-value | PSI | Décision |
|---|---|---|---|---|---|---|
| `temperature` | 28,06 | 35,02 | 0,700 | 3,5 × 10⁻²³⁵ | 3,00 | dérive |
| `humidity` | 60,57 | 47,81 | 0,545 | 1,2 × 10⁻¹³⁶ | 1,65 | dérive |

[Evidently AI](proofs/evidently.txt) donne les mêmes p-values :

![Rapport Evidently](figures/evidently.png)

<details><summary>Régénérer le rapport Evidently (HTML interactif)</summary>

Evidently 0.7.23 n'est pas compatible avec pandas 3 ; il faut un environnement séparé :
```bash
python -m venv .venv-evidently && . .venv-evidently/bin/activate
pip install evidently==0.7.23 "pandas<3"
python -m drift.evidently_report      # reports/evidently_drift.html
```
</details>

## 3. Ce qu'une alerte de dérive dit, et ne dit pas

**La p-value dépend du volume.** Pour un écart sans intérêt pratique (28,0 contre 28,3 °C), le test KS alerte dans 12 % des cas avec 100 mesures et dans 100 % des cas à partir de 5 600. Le détecteur exige donc *aussi* un PSI supérieur à 0,25.

![Limite de la p-value](figures/limite_pvalue.png)

**Une même alerte peut cacher des dégâts très différents.**

![Dérive et performance](figures/derive_vs_performance.png)

- Data drift d'un écart-type sur 9 variables : l'accuracy tombe à **61 %** (variables de taille) ou à **92 %** (texture, symétrie, fractale), avec exactement la même part de variables en dérive, 30 %.
- Concept drift : l'accuracy passe de 98 % à 60 % alors que l'indicateur de dérive reste à **0 %**. Seules les vraies étiquettes le révèlent.

Cette expérience a fixé le seuil d'alerte à 20 % : avec 30 %, la chute à 61 % n'aurait rien déclenché.

## 4. Indicateurs

| Indicateur | Métrique | Seuil | Gravité |
|---|---|---|---|
| Disponibilité | `up` | 0 pendant 30 s | critique |
| Modèle chargé | `model_loaded` | 0 pendant 30 s | critique |
| Erreurs serveur | `api_requests_total{status=~"5.."}` | plus de 5 % | critique |
| Entrées invalides | `api_requests_total{status="422"}` | plus de 10 % | avertissement |
| Latence P95 | `api_request_duration_seconds` | plus de 250 ms pendant 1 min | avertissement |
| Dérive des entrées | `data_drift_feature_ratio` | plus de 20 % des variables | avertissement |
| Prédictions, confiance | `model_predictions_total`, `model_prediction_confidence` | à observer | information |

Règles : [`monitoring/alerts.yml`](monitoring/alerts.yml), validées par `promtool`. Les journaux sont en JSON, une ligne par requête :
```json
{"ts": "2026-12-25T23:40:54.199+00:00", "level": "INFO", "logger": "ml-api", "message": "request", "method": "POST", "path": "/predict", "status": 200, "latency_ms": 2.15}
```

## 5. Procédure d'alerte

```mermaid
flowchart TD
    A[Alerte DeriveDesDonnees] --> B{Panne de capteur, unité<br/>ou format changés ?}
    B -->|oui| C[Corriger la source<br/>ne PAS réentraîner]
    B -->|non| D{Étiquettes récentes<br/>disponibles ?}
    D -->|non| E[Faire étiqueter un échantillon<br/>surveiller de près]
    E --> F
    D -->|oui| F{Performance dégradée ?}
    F -->|non| G[Documenter, mettre à jour<br/>la référence si durable]
    F -->|oui| H[Réentraîner, valider,<br/>promouvoir : TP 7]
    H --> I[Rollback possible<br/>vers l'ancien champion]
```

## 6. Question de synthèse

*Que faut-il vérifier avant de décider de réentraîner le modèle après la détection d'un data drift ?*

1. **La dérive est-elle réelle ?** Écarter une panne, une unité modifiée, une ingestion en double : réentraîner sur des données fausses aggrave le problème.
2. **Est-elle importante ?** Regarder l'ampleur (PSI, écart de moyenne), pas seulement la p-value.
3. **Est-elle durable ?** Saison, événement ponctuel ou nouveau régime ?
4. **Touche-t-elle le modèle ?** Variables influentes ou non ; surtout, performance mesurée sur des étiquettes récentes.
5. **A-t-on de quoi réentraîner ?** Assez de données récentes, étiquetées et contrôlées.
6. **Le nouveau modèle est-il meilleur ?** Le comparer au champion sur des données récentes, puis garder l'ancien pour un retour arrière.

## Écarts volontaires avec le code du cours

- L'étiquette `endpoint` contient la route et non l'URL brute, sinon chaque URL inconnue créerait une série dans Prometheus.
- Les exceptions non gérées sont aussi comptées, en 500.
- Le test KS en ligne corrige son seuil par le nombre de variables (Bonferroni).

## Livrables

| Demandé | Où |
|---|---|
| API instrumentée | [`app/monitoring.py`](app/monitoring.py), [`app/main.py`](app/main.py) |
| Configuration Prometheus | [`monitoring/`](monitoring) (et tableau Grafana) |
| Données de référence et simulées | [`data/`](data), [`drift/simulate.py`](drift/simulate.py) |
| Résultats du test | [`proofs/detection_derive.txt`](proofs/detection_derive.txt) |
| Tableau des indicateurs, procédure | sections 4 et 5 |

**Limites :** les dérives sont simulées ; la fenêtre glissante vit en mémoire et repart de zéro si l'API redémarre.
