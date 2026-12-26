"""TP 7 : chaîne ML complète, des données au service surveillé, en une commande.

    python run_pipeline.py                     # déploiement en processus local (sans Docker)
    python run_pipeline.py --deploy compose    # déploiement avec Docker Compose

Codes retour : 0 déployé, 2 modèle refusé à la validation, 3 smoke tests KO puis retour arrière,
4 retour arrière en échec (intervention humaine requise).
"""
import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from src import registry
from src.deploy import Deployer
from src.stages import params as load_params


class Report:
    """Journalise chaque étape (statut, durée, détail) à l'écran et dans reports/runs.jsonl."""

    def __init__(self, label):
        self.run = {"label": label, "date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "steps": []}
        print(f"\n=== Pipeline : {label} ===")

    def step(self, name, status, t0, detail=""):
        d = time.perf_counter() - t0
        self.run["steps"].append({"name": name, "status": status, "seconds": round(d, 2), "detail": detail})
        print(f"[{status:^7s}] {name:14s} {d:5.1f} s  {detail}", flush=True)

    def close(self, code, champion):
        self.run.update(code=code, champion=champion)
        with open("reports/runs.jsonl", "a") as f:
            f.write(json.dumps(self.run, ensure_ascii=False) + "\n")
        print({0: "Pipeline completed successfully", 2: "Pipeline arrêté : modèle REJETÉ avant déploiement",
               3: "Pipeline annulé : smoke tests KO, retour arrière effectué",
               4: "INCIDENT : le retour arrière a échoué, intervention requise"}[code], f"(champion : version {champion})")
        return code


def run_pipeline(args):
    rep, p = Report(args.label), load_params()
    key = os.getenv("API_KEY") or secrets.token_urlsafe(24)
    uri = os.getenv("MLFLOW_TRACKING_URI") or (
        "http://localhost:5000" if args.deploy == "compose" else f"sqlite:///{Path('mlflow.db').resolve()}")
    dep = Deployer(args.deploy, args.port, key, uri)
    dep.prepare()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()

    # 1 à 3. load_data -> prepare_data -> train_model -> evaluate_model, uniquement ce qui a changé
    t = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "dvc", "repro"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)
    done = re.findall(r"Running stage '(\w+)'", r.stdout)
    rep.step("dvc repro", "OK", t, "exécutées : " + (", ".join(done) or "aucune (à jour ou en cache)"))

    # 4. Validation : seuils absolus et comparaison au champion
    t = time.perf_counter()
    metrics = json.loads(Path("reports/metrics.json").read_text())
    old, old_f1 = registry.champion(client)
    why = registry.gate(metrics, p["gate"], old_f1)
    rep.step("validation", "KO" if why else "OK", t, " ; ".join(why) or f"F1 {metrics['f1']:.4f}, accuracy {metrics['accuracy']:.4f}")
    if why:
        return rep.close(2, old)

    # 5. Enregistrement et promotion
    t = time.perf_counter()
    v = registry.register_model(metrics, p)
    client.set_registered_model_alias(registry.NAME, registry.ALIAS, v)
    rep.step("registre", "OK", t, f"version {v} promue champion (précédente : {old})")

    # 6. Déploiement puis tests de fumée sur le service réel
    t = time.perf_counter()
    dep.deploy()
    rep.step("déploiement", "OK", t, f"{args.deploy}, {dep.url}")
    t = time.perf_counter()
    res = dep.run_smoke_tests(v)
    bad = [f"{n} ({d})" for n, ok, d in res if not ok]
    rep.step("smoke tests", "KO" if bad else "OK", t, f"{len(res) - len(bad)}/{len(res)}" + (" ; KO : " + ", ".join(bad) if bad else ""))
    if not bad:
        return rep.close(0, v)

    # 7. Retour arrière
    t = time.perf_counter()
    client.set_model_version_tag(registry.NAME, v, "status", "rolled_back")
    if old is None:
        client.delete_registered_model_alias(registry.NAME, registry.ALIAS)
        dep.stop()
        rep.step("rollback", "OK", t, "aucune version antérieure : service arrêté")
        return rep.close(3, None)
    client.set_registered_model_alias(registry.NAME, registry.ALIAS, old)
    dep.deploy()
    ok = all(o for _, o, _ in dep.run_smoke_tests(old))
    rep.step("rollback", "OK" if ok else "KO", t, f"champion remis à la version {old}, smoke tests {'OK' if ok else 'KO'}")
    return rep.close(3 if ok else 4, old)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deploy", choices=["process", "compose"], default="process")
    ap.add_argument("--port", type=int, default=int(os.getenv("API_PORT", "8000")))
    ap.add_argument("--label", default="exécution manuelle")
    ap.add_argument("--stop", action="store_true", help="arrêter l'API lancée en mode process")
    a = ap.parse_args()
    if a.stop:
        Deployer("process", a.port, "", "").stop()
    else:
        raise SystemExit(run_pipeline(a))
