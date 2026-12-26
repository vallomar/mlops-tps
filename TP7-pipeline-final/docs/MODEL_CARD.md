# Model card : BreastCancerClassifier

| | |
|---|---|
| **Type** | `StandardScaler` puis régression logistique (`C = 1.0`, graine 42) |
| **Objectif** | support pédagogique pour un cours de MLOps |
| **Entrée** | 30 mesures numériques, dans l'ordre de `sklearn.datasets.load_breast_cancer` |
| **Sortie** | classe (0 maligne, 1 bénigne), probabilité, version du modèle |
| **Entraînement** | 455 cas ; évaluation sur 114 cas, découpage stratifié |
| **Résultats** | accuracy 0,9825 ; F1 0,9861 ; AUC 0,9954 |
| **Erreurs de test** | 1 tumeur maligne classée bénigne, 1 bénigne classée maligne |

## Limites
- **Pas un dispositif médical** : aucune validation clinique.
- 114 cas de test seulement : les scores sont incertains.
- Le F1 est calculé sur la classe *bénigne*. Pour un usage réel, il faudrait surveiller en priorité le rappel de la classe *maligne* (41 sur 42 ici) et choisir le seuil de décision en conséquence.
- Un décalage d'un écart-type des variables de taille fait tomber l'accuracy à 61 % (TP 6).

## Conditions d'utilisation
Démonstration et enseignement. Toute autre utilisation demanderait de nouvelles données, une validation indépendante et un suivi des étiquettes réelles.
