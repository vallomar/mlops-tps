# TP 2 – Transformer un notebook en pipeline reproductible (DVC)

**Mission :** remplacer un notebook (cellules exécutées à la main) par des scripts Python
indépendants orchestrés par DVC. Dataset : Breast Cancer Wisconsin (569 × 30, binaire).
Modèle : `StandardScaler` + `LogisticRegression`.

## Structure
```
ml-reproducible-pipeline/
├── data/raw/            # données brutes (CSV exporté, suivi par DVC)
├── data/processed/      # train.csv / test.csv (sorties DVC)
├── models/              # model.joblib (sortie DVC)
├── reports/metrics.json # métriques (suivies par Git, cache: false)
├── src/prepare.py       # étape 1 : préparation + split stratifié
├── src/train.py         # étape 2 : entraînement
├── src/evaluate.py      # étape 3 : évaluation
├── params.yaml          # paramètres centralisés
├── dvc.yaml / dvc.lock  # définition + empreinte du pipeline
└── requirements.txt
```

## Installation et exécution (environnement propre)
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
dvc repro                          # exécute prepare → train → evaluate
dvc dag                            # visualiser le workflow
dvc metrics show                   # afficher les métriques
```
> Le dépôt Git et DVC sont déjà initialisés (`.git/`, `.dvc/`). Pour un nouveau projet : `git init && dvc init`.

## Étape 8 – Tests de reproductibilité (sortie réelle)
```
$ dvc repro   # Expérience 1 : exécution initiale
Running stage 'prepare':
> python src/prepare.py
Préparation terminée.
Generating lock file 'dvc.lock'
Updating lock file 'dvc.lock'
Running stage 'train':
> python src/train.py
Entraînement terminé.
Updating lock file 'dvc.lock'
Running stage 'evaluate':
> python src/evaluate.py
{'accuracy': 0.9824561403508771, 'precision': 0.9861111111111112, 'recall': 0.9861111111111112, 'f1_score': 0.9861111111111112}
Updating lock file 'dvc.lock'

$ dvc repro   # Expérience 2 : relance sans modification
Stage 'prepare' didn't change, skipping
Stage 'train' didn't change, skipping
Stage 'evaluate' didn't change, skipping
Data and pipelines are up to date.

$ dvc params diff
Path         Param    HEAD    workspace
params.yaml  train.C  1.0     0.1

$ dvc repro   # Expérience 3 : train.C = 0.1
Stage 'prepare' didn't change, skipping
Running stage 'train':
> python src/train.py
Entraînement terminé.
Updating lock file 'dvc.lock'
Running stage 'evaluate':
> python src/evaluate.py
{'accuracy': 0.9736842105263158, 'precision': 0.9726027397260274, 'recall': 0.9861111111111112, 'f1_score': 0.9793103448275862}
Updating lock file 'dvc.lock'

$ dvc metrics diff
Path                  Metric     HEAD     workspace    Change
reports/metrics.json  accuracy   0.98246  0.97368      -0.00877
reports/metrics.json  f1_score   0.98611  0.97931      -0.0068
reports/metrics.json  precision  0.98611  0.9726       -0.01351

$ dvc dag
        +---------+      
        | prepare |      
        +---------+      
         *         **    
       **            *   
      *               ** 
+-------+               *
| train |             ** 
+-------+            *   
         *         **    
          **     **      
            *   *        
        +----------+     
        | evaluate |     
        +----------+     

$ dvc metrics show
Path                  accuracy    f1_score    precision    recall
reports/metrics.json  0.98246     0.98611     0.98611      0.98611
```

| Expérience | Étapes réexécutées | Accuracy | F1 |
|---|---|---|---|
| 1 – initiale (C = 1.0) | prepare, train, evaluate | 0.9825 | 0.9861 |
| 2 – relance sans modification | aucune (tout est à jour) | 0.9825 | 0.9861 |
| 3 – `train.C = 0.1` | train, evaluate (**prepare ignorée**) | 0.9737 | 0.9793 |

La configuration finale conserve **C = 1.0** (meilleur F1).

## Question : pourquoi modifier `train.C` ne refait-il pas la préparation ?
DVC calcule une empreinte (hash) des **dépendances** (`deps`) et **paramètres** (`params`) déclarés
pour chaque étape et la compare à celle enregistrée dans `dvc.lock`. L'étape `prepare` ne dépend que
de `src/prepare.py`, `prepare.test_size` et `prepare.random_state` : aucun n'a changé, donc ses sorties
(`train.csv`, `test.csv`) sont toujours valides et l'étape est sautée. Seul `train` déclare `train.C` ;
il est réexécuté, et `evaluate` aussi puisque sa dépendance `models/model.joblib` a changé.
On gagne du temps et on garantit que les données sont identiques d'une expérience à l'autre.

## Historique Git
```
1cd883c TP2: scripts indépendants + params.yaml + dvc.yaml
e16da66 TP2: expérience 1 - exécution initiale (dvc.lock)
4d1f97f TP2: expérience 3 - train.C=0.1
270a7dc TP2: retour à la meilleure config (C=1.0)
```
