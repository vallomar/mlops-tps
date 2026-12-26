[Sommaire](../README.md) · [Cours 3 →](../Cours3-qualite-donnees)

# Cours 2 : concevoir un pipeline de données pour le ML

> **Livrable pédagogique de la séance.** Concevoir une architecture de pipeline adaptée à un cas d'usage de Machine Learning.

## Cas d'usage : prédire le rendement du riz dans la vallée du fleuve Sénégal

```mermaid
flowchart LR
    S1[Stations météo<br/>JSON, chaque minute] --> K[Dépôt brut]
    S2[Enquêtes agricoles<br/>CSV, par campagne] --> K
    S3[Images satellite, NDVI<br/>tous les 10 jours] --> K
    K[(Data lake<br/>brut, immuable)] --> V{Validation<br/>schéma, plages, doublons}
    V -->|rejet| Q[(Quarantaine)]
    V -->|OK| T[Agrégation par parcelle et par campagne]
    T --> P[(Parquet partitionné<br/>par année)] --> D[Dataset ML versionné, DVC]
    O[Airflow] -.orchestre.-> V & T & D
```

| Point demandé | Choix | Justification |
|---|---|---|
| 1. Problème ML | régression : tonnes/ha par parcelle et par campagne | utile pour planifier intrants, stocks et importations |
| 2. Sources | stations météo, enquêtes agricoles, NDVI satellite | climat, pratiques et état réel des cultures |
| 3. Formats | JSON et CSV en entrée, Parquet ensuite | mesure ci-dessous |
| 4. Ingestion | ELT : le brut est conservé tel quel | on peut recalculer les variables sans recollecter |
| 5. Traitement | batch quotidien | une prévision par campagne n'a pas besoin de temps réel |
| 6. Stockage | stockage objet, puis tables Parquet | peu coûteux ; un entrepôt serait surdimensionné |
| 7. Étapes | ingestion → validation → agrégation → dataset | chaque étape dépend de la précédente |
| 8. Outils | Airflow, pandas, DVC | volumes modestes : Spark et Kafka ne se justifient pas |
| 9. Qualité, idempotence | rejets en quarantaine, clé `(station, jour)` | démonstration ci-dessous |

## Mesures à l'appui

`python etl_demo.py`, sur 345 600 mesures météo **simulées** (4 stations, 60 jours).

![Comparaison des formats](figures/comparaison_formats.png)

Parquet est ici 8 fois plus compact que CSV et 7 fois plus rapide à lire pour une colonne : il compresse par colonne et ne lit que ce qui est demandé.

![Idempotence](figures/idempotence.png)

Un lot relancé trois fois après un incident : l'ajout simple crée 12 doublons et gonfle la pluie totale de 24 %. Le modèle apprendrait sur un climat qui n'a pas existé.

## Questions de réflexion

1. **ETL ou ELT ?** ETL quand il faut transformer *avant* de stocker : données sensibles à anonymiser, cible à schéma strict. ELT quand le stockage est bon marché et que les besoins évoluent.
2. **Pourquoi Parquet pour le Big Data ?** Stockage en colonnes, compression, lecture partielle, schéma inclus dans le fichier.
3. **Kafka ou Spark ?** Kafka *transporte* et conserve des flux d'événements ; Spark *calcule* sur de grands volumes. Ils se complètent.
4. **Airflow transforme-t-il les données ?** Non, il planifie et ordonne des tâches exécutées ailleurs.
5. **Pourquoi l'idempotence ?** Les pannes imposent des relances ; une relance ne doit pas changer le résultat.
6. **Combiner batch et streaming ?** Oui : par exemple des alertes en temps réel et un réentraînement en batch sur les mêmes données brutes.
7. **Comment éviter d'entraîner sur des données incorrectes ?** Des contrôles bloquants avant l'entraînement : c'est l'objet du [cours 3](../Cours3-qualite-donnees).
