# TP 4 – MLflow Model Registry : enregistrement, validation et promotion

**Mission :** enregistrer un modèle scikit-learn dans MLflow sous un nom stable
(`BreastCancerClassifier`), vérifier ses performances, gérer ses versions et n'attribuer
les alias qu'après validation.

## Structure
```
mlflow-registry-project/
├── train_register.py   # entraîne, log params/métriques/modèle, crée une nouvelle version
├── validate_model.py   # seuils accuracy ≥ 0.90 et F1 ≥ 0.90 → alias "candidate" (sinon exit 1)
├── promote_model.py    # candidate validé → alias "champion", puis chargement models:/…@champion
├── show_registry.py    # tableau récapitulatif du registre (preuve)
├── mlflow.db           # backend store SQLite (runs + registre)
├── mlruns/             # artefacts des modèles
└── requirements.txt
```

## Installation et exécution
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python train_register.py --C 1.0     # version 1
python validate_model.py             # → candidate
python promote_model.py              # → champion
mlflow ui --backend-store-uri sqlite:///mlflow.db   # puis http://127.0.0.1:5000 → onglet "Models"
```

## Scénario exécuté (sortie réelle)
Trois versions : une bonne (C=1.0), une volontairement dégradée (C=0.0001), une nouvelle bonne (C=0.5).
```
$ python train_register.py --C 1.0
Registered version: 1
Accuracy: 0.9824561403508771 F1: 0.9861111111111112

$ python validate_model.py
Version: 1
Accuracy: 0.9824561403508771
F1-score: 0.9861111111111112
Validation passed: candidate alias assigned

$ python promote_model.py
Candidate version: 1
Champion alias updated.
Production model loaded: models:/BreastCancerClassifier@champion

$ python train_register.py --C 0.0001
Registered model 'BreastCancerClassifier' already exists. Creating a new version of this model...
Registered version: 2
Accuracy: 0.6578947368421053 F1: 0.7868852459016393

$ python validate_model.py
Version: 2
Accuracy: 0.6578947368421053
F1-score: 0.7868852459016393
Validation failed: promotion rejected

$ python promote_model.py
Candidate version: 1
Champion alias updated.
Production model loaded: models:/BreastCancerClassifier@champion

$ python train_register.py --C 0.5
Registered model 'BreastCancerClassifier' already exists. Creating a new version of this model...
Registered version: 3
Accuracy: 0.9824561403508771 F1: 0.9861111111111112

$ python validate_model.py
Version: 3
Accuracy: 0.9824561403508771
F1-score: 0.9861111111111112
Validation passed: candidate alias assigned

$ python promote_model.py
Candidate version: 3
Champion alias updated.
Production model loaded: models:/BreastCancerClassifier@champion

```

## État final du registre
| Version | C | Accuracy | F1 | Validation | Alias |
|---|---|---|---|---|---|
| 1 | 1.0 | 0.9825 | 0.9861 | passed | - |
| 2 | 0.0001 | 0.6579 | 0.7869 | failed | - |
| 3 | 0.5 | 0.9825 | 0.9861 | passed | candidate, champion |

- La **version 2** a échoué à la validation : tag `validation_status=failed`, aucun alias, et
  `promote_model.py` a laissé `champion` sur la version 1 (le dernier candidat validé).
- La **version 3** a passé la validation : elle devient `candidate`, puis `champion`.
- `promote_model.py` refuse de promouvoir une version sans tag `validation_status=passed`.
- `validate_model.py` sort avec le code 1 en cas d'échec : utilisable comme étape bloquante en CI.

## Question : pourquoi charger un modèle par alias plutôt que par numéro de version ?
L'application charge `models:/BreastCancerClassifier@champion` : elle ne connaît qu'un **rôle**,
pas une version. Promouvoir un nouveau modèle ou faire un **rollback** se résume à déplacer l'alias
dans le registre, **sans modifier ni redéployer le code**. Coder `…/3` en dur obligerait à changer le
code à chaque nouvelle version, risquerait de servir un modèle non validé et rendrait le retour arrière lent.
L'alias rend aussi traçable « quel modèle est en production » à tout instant.

## Question de synthèse
*Comment garantir qu'un modèle enregistré et versionné est réellement prêt pour la production ?*
Enregistrer chaque version avec sa traçabilité complète (run, paramètres, métriques, données, code) ;
la **valider automatiquement** contre des critères d'acceptation explicites sur un jeu de test fixe ;
ne la promouvoir (`candidate` → `champion`) qu'après validation **et approbation** humaine ;
charger le modèle par alias ; puis **surveiller** en production (TP 6) et garder la possibilité de
rollback vers la version précédente.
