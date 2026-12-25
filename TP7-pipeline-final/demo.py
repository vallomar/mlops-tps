"""Démonstration : 4 scénarios réels enchaînés (succès, amélioration, modèle refusé, déploiement annulé).

params.yaml et dvc.lock sont remis à leur état initial à la fin. Usage : python demo.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

SCENARIOS = [("A. Premier déploiement", {}),
             ("B. Nouveau réglage, C = 0,5", {"C": 0.5}),
             ("C. Régression, C = 0,0001", {"C": 0.0001}),
             ("D. Modèle à 29 variables (schéma cassé)", {"n_features": 29})]

if __name__ == "__main__":
    for f in ("mlflow.db", "reports/runs.jsonl"):
        Path(f).unlink(missing_ok=True)
    shutil.rmtree("mlruns", ignore_errors=True)
    params = Path("params.yaml")
    original = params.read_text()
    try:
        for label, change in SCENARIOS:
            p = yaml.safe_load(original)
            p["train"].update(change)
            params.write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True) if change else original)
            subprocess.run([sys.executable, "run_pipeline.py", "--label", label])
    finally:
        params.write_text(original)
        subprocess.run([sys.executable, "-m", "dvc", "repro", "-q"], check=True)
        subprocess.run([sys.executable, "run_pipeline.py", "--stop"])
    runs = [json.loads(l) for l in Path("reports/runs.jsonl").read_text().splitlines()]
    Path("proofs/demo_runs.json").write_text(json.dumps(runs, indent=1, ensure_ascii=False) + "\n")
    attendu = [0, 0, 2, 3]
    print("\nCodes retour :", [r["code"] for r in runs], "| attendus :", attendu)
    raise SystemExit([r["code"] for r in runs] != attendu)
