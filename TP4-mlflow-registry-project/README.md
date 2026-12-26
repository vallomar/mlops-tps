[← TP 3](../TP3-ml-ci-project) · [Sommaire](../README.md) · [TP 5 →](../TP5-ml-inference-service)

# TP 4 — Registre de modèles MLflow : enregistrement, validation et promotion

![MLflow](https://img.shields.io/badge/MLflow-Model%20Registry-0194E2) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)

> **Module :** Data Engineering & MLOps — Master MLDS, FST, Université de Nouakchott (Séance 07)
> **Notebook commenté et exécuté :** [`TP4_notebook.ipynb`](TP4_notebook.ipynb)

## 1. Énoncé
> **Mission :** enregistrer un modèle scikit-learn dans MLflow, vérifier ses performances, gérer ses versions et définir un mécanisme de promotion.
> Validation par seuils Accuracy et F1-score. **Résultat attendu :** un modèle enregistré sous un nom stable, avec une version
> identifiable et un alias attribué **uniquement après validation**.
> **Livrable :** projet fonctionnel, modèle enregistré, au moins deux versions, métriques de validation, alias `candidate`,
> alias `champion` après validation, README et preuves d'exécution.

## 2. Livrables (correspondance avec le barème)
| Critère | Pts | Réalisation |
|---|---|---|
| Entraînement | 3 | `train_register.py` : pipeline scaler + régression logistique, paramètres en CLI (`--C`, `--max_iter`) |
| Enregistrement | 4 | run MLflow (params, métriques, tag dataset, modèle) + `register_model` → `BreastCancerClassifier` |
| Versionnement | 4 | **3 versions** dans le registre |
| Validation | 4 | `validate_model.py` : accuracy ≥ 0.90 et F1 ≥ 0.90 → alias `candidate` + tag `validation_status` ; code retour 1 en cas d'échec |
| Promotion | 3 | `promote_model.py` : refuse toute version non validée, `candidate` → `champion`, chargement `models:/…@champion` |
| Documentation | 2 | ce README + notebook + `show_registry.py` |

## 3. Cycle de vie
```
train_register.py ─► version N ─► validate_model.py ─┬─ seuils OK ─► @candidate ─► promote_model.py ─► @champion
                                                      └─ seuils KO ─► rejet (validation_status=failed)
```

## 4. Scénario exécuté et état final du registre
| Version | C | Accuracy | F1 | Validation | Alias |
|---|---|---|---|---|---|
| 1 | 1.0 | 0.9825 | 0.9861 | passed | — (ancien champion) |
| 2 | 0.0001 | 0.6579 | 0.7869 | **failed** | — |
| 3 | 0.5 | 0.9825 | 0.9861 | passed | **candidate, champion** |

![Validation des versions](figures/versions_validation.png)

![Interface du registre](figures/mlflow_registry.png)

- La **v1** passe la validation et devient `champion`.
- La **v2** (réentraînement raté) est rejetée : aucun alias, et le `champion` reste sur la v1.
- La **v3** est validée puis promue `champion`.
- Un **rollback** se fait en une ligne (`set_registered_model_alias(..., "champion", "1")`), sans toucher au code (démontré dans le notebook).

Le registre complet (`mlflow.db` + `mlruns/`) est versionné : `python show_registry.py` ou `mlflow ui` permettent de le consulter.

## 5. Questions
**Pourquoi charger un modèle par alias plutôt que par numéro de version ?**
L'application dépend d'un **rôle** (`@champion`) et non d'une version. Promouvoir ou revenir en arrière se fait dans le registre,
**sans modifier ni redéployer le code**. Coder `models:/…/3` en dur forcerait un changement de code à chaque version, avec le
risque de servir une version non validée. L'alias rend aussi la production traçable : on sait à tout moment quelle version est servie.

**Comment garantir qu'un modèle enregistré et versionné est réellement prêt pour la production ?**
Traçabilité complète de chaque version (code, données, paramètres, métriques), **validation automatique** contre des critères
d'acceptation explicites, **promotion en deux temps** (`candidate` automatique, puis `champion` après approbation), chargement
par alias avec rollback immédiat, puis **surveillance** en production.
*Enregistrer. Valider. Promouvoir. Surveiller.*

## 6. Reproduire
```bash
cd TP4-mlflow-registry-project
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python train_register.py --C 1.0      && python validate_model.py && python promote_model.py
python train_register.py --C 0.0001   && python validate_model.py      # rejetée
python train_register.py --C 0.5      && python validate_model.py && python promote_model.py
python show_registry.py
mlflow ui --backend-store-uri sqlite:///mlflow.db   # onglet "Models"
```
> Le dépôt contient déjà un registre rempli ; pour repartir de zéro, supprimer `mlflow.db` et `mlruns/`.
