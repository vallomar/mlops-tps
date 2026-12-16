# show_registry.py — affiche l'état du registre (versions, métriques, statut, alias)
import mlflow
from mlflow import MlflowClient

MODEL_NAME = "BreastCancerClassifier"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

rm = client.get_registered_model(MODEL_NAME)
aliases = {}
for alias, version in rm.aliases.items():
    aliases.setdefault(str(version), []).append(alias)

print(f"| Version | C | Accuracy | F1 | Validation | Alias |")
print(f"|---|---|---|---|---|---|")
for v in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)):
    run = client.get_run(v.run_id)
    m, p = run.data.metrics, run.data.params
    print(f"| {v.version} | {p.get('C')} | {m['accuracy']:.4f} | {m['f1_score']:.4f} | "
          f"{v.tags.get('validation_status', '-')} | {', '.join(aliases.get(str(v.version), [])) or '-'} |")
