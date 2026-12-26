"""Vérifie un service RÉELLEMENT lancé (tableau « Vérification et mesure » de l'énoncé) et mesure la latence.

Usage : python scripts/check_service.py [--url http://localhost:8000] [--n 500] [--tag docker]
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from sklearn.datasets import load_breast_cancer

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--tag", default="local")
a = ap.parse_args()
X = load_breast_cancer().data

cases = [("Disponibilité", "GET", "/health", None, 200),
         ("Documentation", "GET", "/docs", None, 200),
         ("Entrée valide", "POST", "/predict", {"features": X[0].tolist()}, 200),
         ("Entrée incomplète", "POST", "/predict", {"features": [1.0, 2.0]}, 422),
         ("Type incorrect", "POST", "/predict", {"features": ["abc"] * 30}, 422)]
failed = 0
with httpx.Client(base_url=a.url, timeout=30) as c:
    print(f"$ python scripts/check_service.py --url {a.url}")
    for name, method, path, body, want in cases:
        r = c.request(method, path, json=body)
        ok = r.status_code == want
        failed += not ok
        extra = r.text if path in ("/health",) or name == "Entrée valide" else ""
        print(f"{'PASS' if ok else 'FAIL'}  {name:18s} {method:4s} {path:9s} HTTP {r.status_code} (attendu {want}) {extra}")

    def call(i):
        t = time.perf_counter()
        r = c.post("/predict", json={"features": X[i % len(X)].tolist()})
        return (time.perf_counter() - t) * 1000, r.status_code

    [call(i) for i in range(30)]  # échauffement
    out = {}
    for k in (1, 4, 16):
        t = time.perf_counter()
        with ThreadPoolExecutor(k) as ex:
            res = list(ex.map(call, range(a.n)))
        el = time.perf_counter() - t
        ms = np.array([m for m, _ in res])
        err = sum(s != 200 for _, s in res)
        failed += err
        out[k] = dict(latences_ms=ms.round(3).tolist(), debit=a.n / el, erreurs=err)
        p = np.percentile(ms, [50, 95, 99])
        print(f"Latence, {k:2d} client(s) : moyenne {ms.mean():6.2f} ms | médiane {p[0]:6.2f} | P95 {p[1]:6.2f} | "
              f"P99 {p[2]:6.2f} | {a.n / el:5.0f} req/s | erreurs {err}/{a.n}")
Path("proofs").mkdir(exist_ok=True)
Path(f"proofs/latence_{a.tag}.json").write_text(json.dumps(out))
raise SystemExit(bool(failed))
