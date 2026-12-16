# promote_model.py — promeut la version "candidate" validée en "champion"
import mlflow
from mlflow import MlflowClient

MODEL_NAME = "BreastCancerClassifier"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

# Retrieve the validated candidate
candidate = client.get_model_version_by_alias(MODEL_NAME, "candidate")
print("Candidate version:", candidate.version)

if candidate.tags.get("validation_status") != "passed":
    raise SystemExit("Candidate has not passed validation: promotion refused")

# Promotion after validation and approval
client.set_registered_model_alias(MODEL_NAME, "champion", candidate.version)
print("Champion alias updated.")

# The production application can load the alias
model_uri = f"models:/{MODEL_NAME}@champion"
model = mlflow.pyfunc.load_model(model_uri)
print("Production model loaded:", model_uri)
