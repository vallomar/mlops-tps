"""Déploiement de l'API (processus local ou Docker Compose) et tests de fumée HTTP."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
from sklearn.datasets import load_breast_cancer

PID = Path(".runtime/api.pid")


class Deployer:
    def __init__(self, mode, port, api_key, tracking_uri):
        self.mode, self.url = mode, f"http://localhost:{port}"
        self.port, self.key, self.uri = str(port), api_key, tracking_uri

    def compose(self, *a):
        subprocess.run(["docker", "compose", *a], check=True)

    def prepare(self):
        if self.mode == "compose":
            self.compose("up", "-d", "--build", "--wait", "mlflow")

    def deploy(self):
        """Redémarre le service, qui charge alors la version portant l'alias champion."""
        if self.mode == "compose":
            self.compose("up", "-d", "--force-recreate", "--no-deps", "api")
            self.compose("up", "-d", "prometheus")
        else:
            self.stop()
            PID.parent.mkdir(exist_ok=True)
            env = {**os.environ, "API_KEY": self.key, "MLFLOW_TRACKING_URI": self.uri}
            log = open(PID.parent / "api.log", "a")
            p = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", self.port, "--no-access-log"],
                                 env=env, stdout=log, stderr=log, start_new_session=True)
            PID.write_text(str(p.pid))
        for _ in range(120):
            try:
                httpx.get(self.url + "/health", timeout=2)
                return
            except httpx.HTTPError:
                time.sleep(0.5)
        raise RuntimeError("L'API ne démarre pas")

    def stop(self):
        if self.mode == "compose":
            return self.compose("stop", "api")
        if PID.exists():
            try:
                os.kill(int(PID.read_text()), signal.SIGTERM)
            except ProcessLookupError:
                pass
            PID.unlink()
            for _ in range(50):  # attendre la libération du port
                try:
                    httpx.get(self.url + "/health", timeout=1)
                    time.sleep(0.1)
                except httpx.HTTPError:
                    return

    def run_smoke_tests(self, version):
        """[(test, ok, détail)] : le service déployé répond-il correctement, avec la bonne version ?"""
        X, h = load_breast_cancer().data, {"X-API-Key": self.key}
        res = []
        with httpx.Client(base_url=self.url, timeout=10) as c:
            def check(name, r, code, cond=lambda b: True):
                ok = r.status_code == code and cond(r.json() if "json" in r.headers.get("content-type", "") else r.text)
                res.append((name, ok, f"HTTP {r.status_code}"))
            check(f"/health sert la version {version}", c.get("/health"), 200, lambda b: b["version"] == version)
            check("prédiction, cas malin", c.post("/predict", json={"features": X[0].tolist()}, headers=h), 200,
                  lambda b: b["label"] == "malignant")
            check("prédiction, cas bénin", c.post("/predict", json={"features": X[19].tolist()}, headers=h), 200,
                  lambda b: b["label"] == "benign")
            check("entrée invalide refusée", c.post("/predict", json={"features": [1]}, headers=h), 422)
            check("sans clé API refusé", c.post("/predict", json={"features": X[0].tolist()}), 401)
            check("origine du modèle traçable", c.get("/model-info", headers=h), 200, lambda b: bool(b["data_train_md5"]))
            check("/metrics exposé", c.get("/metrics"), 200, lambda b: "api_requests_total" in b)
        return res
