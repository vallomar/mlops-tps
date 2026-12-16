# TP 3 – Automatisation des tests (pytest + GitHub Actions)

**Mission :** vérifier automatiquement le projet ML (données, modèle, prédictions, performance)
à chaque `push` / `pull request` sur `main`. Modèle : régression logistique, dataset Breast Cancer Wisconsin.

## Structure
```
ml-ci-project/
├── src/model.py                 # load_data, build_model, get_data_split + seuils
├── src/train.py                 # entraînement + métriques
├── tests/test_data.py           # 4 tests données (forme, valeurs manquantes, cible binaire, stratification)
├── tests/test_model.py          # 4 tests modèle (prédictions, probabilités, déterminisme)
├── tests/test_performance.py    # test BLOQUANT : accuracy ≥ 0.90 et F1 ≥ 0.90
├── .github/workflows/ml-tests.yml
└── requirements.txt
```

## Exécution locale
```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
pytest -v
```

## Résultat (main)
```
collecting ... collected 9 items

tests/test_data.py::test_data_shape PASSED                               [ 11%]
tests/test_data.py::test_no_missing_values PASSED                        [ 22%]
tests/test_data.py::test_binary_target PASSED                            [ 33%]
tests/test_data.py::test_split_is_stratified_and_disjoint PASSED         [ 44%]
tests/test_model.py::test_data_shape PASSED                              [ 55%]
tests/test_model.py::test_training_and_predictions PASSED                [ 66%]
tests/test_model.py::test_probabilities_are_valid PASSED                 [ 77%]
tests/test_model.py::test_training_is_deterministic PASSED               [ 88%]
tests/test_performance.py::test_minimum_performance PASSED               [100%]

============================== 9 passed in 0.99s ===============================
```

## Preuve que les tests sont bloquants (branche `feature/update-model`)
Commit `Update model: C=0.0001` — régularisation excessive volontaire :
```
tests/test_data.py::test_data_shape PASSED                               [ 11%]
tests/test_data.py::test_no_missing_values PASSED                        [ 22%]
tests/test_data.py::test_binary_target PASSED                            [ 33%]
tests/test_data.py::test_split_is_stratified_and_disjoint PASSED         [ 44%]
tests/test_model.py::test_data_shape PASSED                              [ 55%]
tests/test_model.py::test_training_and_predictions PASSED                [ 66%]
tests/test_model.py::test_probabilities_are_valid PASSED                 [ 77%]
tests/test_model.py::test_training_is_deterministic PASSED               [ 88%]
tests/test_performance.py::test_minimum_performance FAILED               [100%]
E       AssertionError: {'accuracy': 0.6578947368421053, 'f1_score': 0.7868852459016393}
tests/test_performance.py:8: AssertionError
FAILED tests/test_performance.py::test_minimum_performance - AssertionError: ...
========================= 1 failed, 8 passed in 1.02s ==========================
```
Correction (`Fix model: retour à C=1.0`) → `9 passed`. Sur GitHub, le check rouge empêche le merge
si la règle de protection de branche « Require status checks to pass » est activée sur `main`.

## Publier sur GitHub et déclencher le workflow
```bash
# 1. créer un dépôt vide "ml-ci-project" sur github.com/vallomar
git remote add origin https://github.com/vallomar/ml-ci-project.git
git push -u origin main
git push -u origin feature/update-model
# 2. ouvrir une Pull Request feature/update-model → main
# 3. onglet "Actions" : un run par push/PR ; faire une capture d'écran comme preuve
```
Le workflow : checkout → Python 3.11 → `pip install -r requirements.txt` → `pytest -v`.
Si un test échoue, le job retourne un code ≠ 0 et le check est marqué ❌.

## Historique Git
```
*   174e25c Merge feature/update-model
|\  
| * f472fb1 Fix model: retour à C=1.0 (tests verts)
| * 58bd479 Update model: C=0.0001 (régression volontaire)
|/  
* f40b46b Initial ML project
```

## Question de synthèse
*Comment garantir qu'une modification du code ne dégrade pas la qualité d'un système ML ?*
En plaçant une barrière automatique entre la modification et la branche principale :
1. **tests de données** (schéma, valeurs manquantes, distribution de la cible) ;
2. **tests du modèle** (forme et domaine des prédictions, probabilités valides, déterminisme grâce à la graine) ;
3. **tests de performance** avec des seuils d'acceptation explicites (accuracy, F1) sur un jeu de test fixe ;
4. exécution **systématique** par la CI à chaque push/PR, sur un environnement propre ;
5. **protection de branche** : aucun merge tant que la CI n'est pas verte.
Une régression (comme `C=0.0001` ci-dessus) est donc détectée avant d'atteindre `main`.
