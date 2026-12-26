# Rapport technique : chaîne MLOps de bout en bout

Omar Med Vall, C22452. Master MLDS, FST, Université de Nouakchott, 2026-2027.

## 1. Problème

Classer une tumeur du sein (bénigne ou maligne) à partir de 30 mesures est ici un prétexte : le jeu de données est propre et le modèle simple. Le vrai sujet est de passer d'un modèle qui marche dans un notebook à un service **reproductible, contrôlé, traçable et réversible**.

## 2. Architecture

| Étape | Outil | Garantie |
|---|---|---|
| Préparation, entraînement, évaluation | DVC, scikit-learn | mêmes entrées, mêmes sorties ; seul le nécessaire est recalculé |
| Contrôles qualité | pandas | des données invalides arrêtent le pipeline |
| Validation | Python, `params.yaml` | critères écrits avant l'entraînement |
| Suivi et registre | MLflow | chaque version est reliée au code, aux données et aux paramètres |
| Service | FastAPI, Docker | environnement figé, entrées validées, clé API |
| Vérification après déploiement | smoke tests HTTP | le service réel est testé, pas seulement le modèle |
| Surveillance | Prometheus | erreurs, latence, dérive, alertes |
| Automatisation | GitHub Actions | tests, audit et déploiement complet à chaque modification |

## 3. Choix techniques

- **Régression logistique** : F1 de 0,986 sur le jeu de test. Un modèle plus lourd n'apporterait rien à l'objectif.
- **Double validation** : des seuils absolus (0,90) et une comparaison au champion (recul maximal de 0,005). Le seuil seul laisserait passer une régression de 0,98 à 0,91.
- **Alias `champion`** : l'API ne connaît pas de numéro de version. Promotion et retour arrière se font dans le registre.
- **`git_dirty`** : si le code ou les paramètres ne sont pas commités, la version le signale au lieu de prétendre être reproductible.
- **Codes retour distincts** (0, 2, 3, 4) : la CI sait si le modèle a été refusé, annulé ou si le retour arrière lui-même a échoué.

## 4. Résultats

| Métrique (114 cas de test) | Valeur |
|---|---|
| Accuracy | 0,9825 |
| F1 | 0,9861 |
| Précision, rappel | 0,9861, 0,9861 |
| AUC | 0,9954 |

Avec 114 cas, une seule erreur déplace l'accuracy de 0,9 point : les écarts entre `C = 0,5` et `C = 1` ne sont pas interprétables. En validation croisée sur l'entraînement (TP 1), le F1 est de 0,981.

Les 4 scénarios de démonstration donnent les codes retour attendus : 0, 0, 2, 3.

**Un défaut trouvé grâce à la démonstration :** à la première exécution, le retour arrière était annoncé en échec, car le numéro de version était comparé comme entier d'un côté et comme texte de l'autre. Le code retour 4 a été ajouté à cette occasion : un retour arrière raté doit être visible.

## 5. Niveau de maturité

Entre les niveaux 2 et 3 du cours : tests, validation et déploiement sont automatisés, la surveillance est active. Il manque le réentraînement déclenché par des données nouvelles et la gestion des rôles.

## 6. Limites

- **Exposition brève d'un mauvais modèle** : l'alias est déplacé avant les smoke tests, comme dans l'ordre de l'énoncé. En production, il faudrait tester la nouvelle version sur une instance séparée avant de basculer (déploiement canary ou blue-green).
- **Coupure au déploiement** : l'API redémarre, soit quelques secondes d'indisponibilité.
- **Jeu de test réutilisé** : le même jeu sert à toutes les validations. À la longue, il faudrait le renouveler.
- **Données publiques et figées** : aucune étiquette réelle n'arrive en production, donc pas de détection possible du concept drift.
- **Cache DVC local** : pas de stockage distant partagé. Les données sont régénérées depuis scikit-learn.
- **MLflow sans authentification** : le port est limité à la machine hôte.

## 7. Diagnostic d'incident

| Symptôme | Vérifier | Action |
|---|---|---|
| `/health` répond 503 | journaux de l'API, serveur MLflow, alias `champion` | relancer MLflow, puis l'API |
| `/predict` répond 401 | en-tête `X-API-Key` | corriger le client ou renouveler la clé |
| `/predict` répond 500 | journaux JSON, `/model-info` | remettre l'alias sur la version précédente, redémarrer l'API |
| Beaucoup de 422 | format envoyé par le client | contacter le client |
| Alerte de dérive | [procédure du TP 6](../../TP6-monitoring-drift/README.md#5-procédure-dalerte) | diagnostiquer avant de réentraîner |
