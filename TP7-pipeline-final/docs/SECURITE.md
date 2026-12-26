# Sécurité

| Risque | Mesure | Vérification |
|---|---|---|
| Secret publié | `.env` ignoré par Git et Docker, `.env.example` sans valeur | [`tests/test_security.py`](../tests/test_security.py) |
| Appel non autorisé | clé `X-API-Key` sur `/predict` et `/model-info`, comparaison à temps constant | 6 tests de refus (401) |
| Oubli de configuration | l'API refuse de démarrer sans clé d'au moins 16 caractères | `app/main.py` |
| Fuite d'information | les erreurs 500 ne renvoient aucun détail technique | test dédié |
| Entrées malveillantes | exactement 30 nombres finis, sinon 422 | tests |
| Conteneur compromis | utilisateur non root, système de fichiers en lecture seule, aucune capacité Linux | [`compose.yaml`](../compose.yaml) |
| Dépendance vulnérable | versions figées, `pip-audit` bloquant dans la CI | workflow TP7 |
| Registre exposé | MLflow et Prometheus accessibles depuis la machine hôte uniquement | `compose.yaml` |

`/health` et `/metrics` sont publics pour la supervision. En production, `/metrics` serait limité au réseau interne.

## Exception d'audit

`pip-audit` signale **CVE-2026-137940** dans Pillow 13.0.0 (division entière dans `ImageMath` sur une image TIFF piégée). Elle est ignorée explicitement dans la CI, car :
- 13.0.0 est la dernière version et aucune version corrigée n'existe au 26 décembre 2026 ; la version antérieure vérifiée (12.2.0) a bien davantage de failles ;
- Pillow est une dépendance indirecte (mlflow, matplotlib) et l'API ne lit aucune image.

À réexaminer dès la publication d'un correctif.

## Rôles

| Rôle | Droits à accorder |
|---|---|
| Data scientist | écrire des runs MLflow, pas l'alias `champion` |
| ML engineer | pipeline, déploiement, promotion |
| Administrateur | secrets, infrastructure |
| Auditeur | lecture des journaux et du registre |
| Utilisateur de l'API | `/predict` avec sa propre clé |

**Non couvert :** une seule clé partagée, pas de limitation de débit, pas de HTTPS (à placer devant l'API avec un proxy), pas d'analyse de l'image Docker (Trivy).
