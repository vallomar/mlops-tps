[← Cours 2](../Cours2-conception-pipeline-donnees) · [Sommaire](../README.md) · [TP 1 →](../TP1-git-mlflow)

# Cours 3 : plan de contrôle qualité avant entraînement

> **Livrable pédagogique de la séance.** Une grille documentée de contrôles, accompagnée d'un schéma du processus de validation. Ici, la grille est aussi **exécutable** : `python run_checks.py`.

```mermaid
flowchart LR
    A[Dataset brut] --> B[Schéma, types] --> C[Complétude, unicité] --> D[Plages, cohérence] --> E[Leakage, échantillonnage] --> F{Contrôle bloquant<br/>en échec ?}
    F -->|oui| G[Arrêt + rapport]
    F -->|non| H[Version DVC] --> I[Entraînement]
```

## La grille à l'épreuve

La grille est appliquée aux données d'origine, puis à une copie où des défauts **connus** ont été injectés : capteur en panne, erreur d'unité, colonnes inversées, signe erroné, lot ingéré deux fois, variable connue après le diagnostic.

![Grille de contrôle](figures/grille_qualite.png)

Les six défauts sont retrouvés et le nombre de lignes touchées est exact ([journal](proofs/controles_qualite.txt)).

## Plan de contrôle

| Point demandé | Réponse |
|---|---|
| 1. Cas d'usage, cible | tumeur maligne (0) ou bénigne (1) |
| 2. Sources, structure | Breast Cancer Wisconsin, 569 × 30 variables numériques |
| 3. Dimensions de qualité | complétude, unicité, validité, cohérence, représentativité |
| 4. Schéma | 31 colonnes exactement, toutes numériques |
| 5. Règles métier, seuils | mesures ≥ 0 ; « worst » ≥ « mean » ; périmètre ≈ 2π × rayon à 25 % près |
| 6. Valeurs manquantes | moins de 1 % par variable, sinon arrêt ; au-dessous, imputation par la médiane **apprise sur train** |
| 7. Doublons, anomalies | doublons bloquants ; valeurs extrêmes (5 MAD) signalées mais **non supprimées** |
| 8. Leakage, biais | alerte si une variable seule atteint une AUC de 0,99 ; un seul centre, population non représentative |
| 9. Séparation | 80/20 stratifié, graine 42 ; réglages par validation croisée sur train |
| 10. Versionnement | empreinte SHA-256 du dataset, DVC ([TP 2](../TP2-ml-reproducible-pipeline)) |

## Pourquoi le leakage est le piège le plus dangereux

Données : du **bruit pur**, avec des étiquettes tirées au hasard. Il n'y a rien à apprendre, le score honnête est 50 %. Choisir les 20 « meilleures » variables *avant* la validation croisée suffit à afficher 86 %.

![Fuite de données](figures/fuite_de_donnees.png)

## Questions de réflexion

1. **Une valeur extrême est-elle une erreur ?** Non. Ici, 30 cas extrêmes sont signalés dans les données d'origine ; en médecine, ce sont peut-être les plus importants. On examine, on ne supprime pas d'office.
2. **MCAR, MAR, MNAR ?** MCAR : l'absence est due au hasard. MAR : elle dépend de variables observées (appareil ancien). MNAR : elle dépend de la valeur manquante elle-même (revenu élevé non déclaré), cas le plus difficile.
3. **Pourquoi ajuster l'imputation sur train ?** Sinon la moyenne ou la médiane contient de l'information du test, et l'évaluation devient optimiste.
4. **Quand un split aléatoire est-il inadapté ?** Séries temporelles (couper par date), plusieurs lignes par patient (couper par patient), données spatiales.
5. **Reconnaître un target leakage ?** Score trop beau, une variable qui domine tout, une variable qui n'existe pas encore au moment de prédire.
6. **Git ou DVC ?** Git versionne le code et les petits fichiers texte ; DVC versionne les gros fichiers et ne laisse que leur empreinte dans Git.
7. **Pourquoi versionner les données ?** Le même code sur d'autres données donne un autre modèle : sans version des données, un résultat ne peut être ni reproduit ni expliqué.
8. **Quels contrôles doivent bloquer ?** Schéma, valeurs impossibles, doublons, leakage, cible invalide. Les valeurs extrêmes restent une alerte.
