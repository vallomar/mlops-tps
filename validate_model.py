# validate_model.py — vérifie la dernière version et lui attribue l'alias "candidate" si elle passe les seuils
import sys

import mlflow
from mlflow import MlflowClient

MODEL_NAME = "BreastCancerClassifier"
MIN_ACCURACY = 0.90
MIN_F1 = 0.90

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

versions = client.search_model_versions(f"name='{MODEL_NAME}'")
if not versions:
    raise RuntimeError("No registered model version found")

latest = max(versions, key=lambda v: int(v.version))
run = client.get_run(latest.run_id)
accuracy = run.data.metrics["accuracy"]
f1 = run.data.metrics["f1_score"]

print("Version:", latest.version)
print("Accuracy:", accuracy)
print("F1-score:", f1)

if accuracy >= MIN_ACCURACY and f1 >= MIN_F1:
    client.set_registered_model_alias(MODEL_NAME, "candidate", latest.version)
    client.set_model_version_tag(MODEL_NAME, latest.version, "validation_status", "passed")
    print("Validation passed: candidate alias assigned")
else:
    client.set_model_version_tag(MODEL_NAME, latest.version, "validation_status", "failed")
    print("Validation failed: promotion rejected")
    sys.exit(1)
