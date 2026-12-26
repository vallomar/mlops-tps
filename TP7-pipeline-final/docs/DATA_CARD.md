# Data card : Breast Cancer Wisconsin (Diagnostic)

| | |
|---|---|
| **Origine** | Wolberg, Street et Mangasarian, Université du Wisconsin ; dépôt UCI ; distribué avec scikit-learn |
| **Collecte** | images numérisées de ponctions à l'aiguille fine, noyaux cellulaires mesurés |
| **Contenu** | 569 cas, 30 variables (moyenne, erreur type et pire valeur de 10 mesures) |
| **Étiquette** | 0 maligne (212 cas), 1 bénigne (357 cas) |
| **Qualité** | aucune valeur manquante, aucun doublon ([contrôles](../reports/data_quality.json)) |
| **Version** | empreintes md5 dans [`dvc.lock`](../dvc.lock) |

## Biais et restrictions
- Un seul centre, données anciennes : la population n'est pas représentative.
- 37 % de cas malins, bien plus que dans un dépistage : les probabilités ne sont pas transposables.
- Ni âge, ni origine, ni antécédents : aucun contrôle d'équité entre groupes n'est possible.
- Données sans identité, utilisées ici pour l'enseignement uniquement.
