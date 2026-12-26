[← TP 2](../TP2-ml-reproducible-pipeline) · [Sommaire](../README.md) · [TP 4 →](../TP4-mlflow-registry-project)

# TP 3 — CI/CD/CT appliqués au ML : tests automatisés avec pytest et GitHub Actions

[![TP3 - ML Tests](https://github.com/vallomar/mlops-tps/actions/workflows/tp3-ml-tests.yml/badge.svg)](https://github.com/vallomar/mlops-tps/actions/workflows/tp3-ml-tests.yml)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC) ![Python](https://img.shields.io/badge/Python-3.11-blue)

> **Module :** Data Engineering & MLOps — Master MLDS, FST, Université de Nouakchott (Séance 06)
> **Notebook commenté et exécuté :** [`TP3_notebook.ipynb`](TP3_notebook.ipynb)

## 1. Énoncé
> **Mission :** mettre en place un système de tests automatisés qui vérifie le projet ML après une modification du code.
> Modèle : régression logistique — Dataset : Breast Cancer Wisconsin — Tests : données, modèle, prédictions, performance —
> Automatisation : pytest et GitHub Actions. Publier le projet, créer une branche `feature/update-model`, modifier le code, vérifier l'onglet *Actions*.
> **Livrable :** dépôt GitHub, code organisé, tests pytest, workflow GitHub Actions, historique d'une modification, preuve de l'exécution.

## 2. Livrables (correspondance avec le barème)
| Critère | Pts | Réalisation |
|---|---|---|
| Organisation du projet | 3 | `src/` (code), `tests/` (tests), `.github/workflows/` (CI), `requirements.txt` |
| Tests unitaires | 4 | forme des données, valeurs manquantes, cible binaire, stratification, forme et domaine des prédictions |
| Tests ML | 5 | probabilités valides, déterminisme, **seuils de performance bloquants** (accuracy ≥ 0.90, F1 ≥ 0.90), modèle meilleur qu'une baseline naïve |
| Configuration CI | 5 | workflow déclenché sur `push` et `pull_request` vers `main`, runner Ubuntu, Python 3.11 |
| Documentation | 3 | ce README + notebook |

## 3. Structure
```
TP3-ml-ci-project/
├── src/model.py                  # load_data, build_model, get_data_split + seuils d'acceptation
├── src/train.py                  # entraînement + métriques
├── tests/test_data.py            # 4 tests sur les données
├── tests/test_model.py           # 4 tests sur le modèle et les prédictions
├── tests/test_performance.py     # 2 tests de performance BLOQUANTS (seuils + baseline naïve)
├── .github/workflows/ml-tests.yml
└── requirements.txt
```
> Le dépôt `mlops-tps` regroupe les 4 TP. GitHub n'exécute que les workflows placés à la racine : le workflow actif est
> [`.github/workflows/tp3-ml-tests.yml`](../.github/workflows/tp3-ml-tests.yml) (mêmes étapes, avec `working-directory: TP3-ml-ci-project`).

## 4. Résultats
**Local :** `10 passed` (9 tests au départ, plus 1 ajouté par la PR #1).

**Preuve que les tests sont bloquants :** sur la branche `feature/update-model`, la régularisation est poussée à `C = 0.0001`.
Le code s'exécute sans erreur et les 8 tests techniques passent, **mais** le test de performance échoue :
```
E       AssertionError: {'accuracy': 0.6578947368421053, 'f1_score': 0.7868852459016393}
FAILED tests/test_performance.py::test_minimum_performance
1 failed, 8 passed
```
Après correction, la CI repasse au vert et la branche est fusionnée.

### Preuves d'exécution sur GitHub (scénario de l'énoncé rejoué)
| Étape | Commit | Run GitHub Actions | Résultat |
|---|---|---|---|
| Projet publié sur `main` | `4f9950d` | [run #49767195313](https://github.com/vallomar/mlops-tps/actions/runs/49767195313) | ✅ 9 tests passés |
| Branche `feature/update-model`, [PR #1](https://github.com/vallomar/mlops-tps/pull/1) : `C = 0.0001` | `39c59b7` | [run #49767215829](https://github.com/vallomar/mlops-tps/actions/runs/49767215829) | ❌ `test_minimum_performance` échoue (accuracy 0.66) : **PR bloquée** |
| Correction + nouveau test ML (le modèle doit battre une baseline naïve de +20 points) | `bfd811c` | [run #49768013544](https://github.com/vallomar/mlops-tps/actions/runs/49768013544) | ✅ 10 tests passés : PR fusionnable |

Extrait du log du run ❌ :
```
tests/test_performance.py::test_minimum_performance FAILED               [100%]
E       AssertionError: {'accuracy': 0.6578947368421053, 'f1_score': 0.7868852459016393}
========================= 1 failed, 8 passed in 0.76s ==========================
```
> Le notebook documente la phase locale (9 tests) ; la PR #1 ajoute le 10ᵉ test `test_model_beats_naive_baseline`.

## 5. Question de synthèse
*Comment garantir qu'une modification du code ne dégrade pas la qualité d'un système de Machine Learning ?*
1. **Tester trois couches** : les données (schéma, qualité), le code et le modèle (formes, domaines, déterminisme) et la **performance** (seuils explicites sur un jeu de test fixe).
2. **Rendre les tests déterministes** (graine et split fixés) pour qu'un échec signale un vrai problème.
3. **Automatiser** : la CI exécute tout à chaque push ou PR, sur un environnement propre.
4. **Bloquer** : protection de branche, merge uniquement si la CI est verte.
5. **Tracer** : chaque modification est un commit relié à un run CI.

L'exemple ci-dessus le montre : un code « qui marche » peut produire un mauvais modèle, et seuls les tests ML le détectent.

## 6. Les tests détectent-ils vraiment les fautes ?
Un test qui passe toujours ne prouve rien. `python fault_injection.py` injecte cinq fautes dans une copie du projet et relance `pytest` à chaque fois :

![Fautes et tests](figures/matrice_fautes_tests.png)

Deux fautes, la régularisation extrême et les étiquettes permutées, ne sont vues **que** par le test de performance : le code tourne, les formes sont correctes, mais le modèle est mauvais.

![Seuil de performance](figures/seuil_performance.png)

![Sortie réelle](figures/terminal_pytest.png)

Journaux des runs GitHub Actions en échec puis corrigés : [`proofs/github_actions_pr1.txt`](proofs/github_actions_pr1.txt)

## 7. Reproduire
```bash
cd TP3-ml-ci-project
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pytest -v
```
