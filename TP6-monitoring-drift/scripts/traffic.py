"""Génère un trafic réel vers l'API, par phases. Usage : python scripts/traffic.py normal:80 drift:90 invalid:80

normal : lignes du jeu de test ; drift : 9 variables de taille décalées d'un écart-type ; invalid : 30 % de requêtes tronquées
"""
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

d = load_breast_cancer(as_frame=True)
Xtr, Xte, *_ = train_test_split(d.data, d.target, test_size=.2, random_state=42, stratify=d.target)
size = np.array([any(k in c for k in ("radius", "perimeter", "area")) for c in d.data])
shift, X, rng = size * Xtr.std().values, Xte.values, np.random.default_rng(0)
RPS = 8
log = Path("proofs/phases.jsonl")
with httpx.Client(base_url="http://localhost:8000", timeout=5) as c:
    for spec in sys.argv[1:]:
        phase, dur = spec.split(":")
        start, codes = time.time(), {}
        while (t := time.time()) - start < float(dur):
            x = X[rng.integers(len(X))] + (shift if phase == "drift" else 0)
            if phase == "invalid" and rng.random() < .3:
                x = x[:7]
            try:
                s = c.post("/predict", json={"features": x.tolist()}).status_code
            except httpx.HTTPError:
                s = "connexion refusée"
            codes[s] = codes.get(s, 0) + 1
            time.sleep(max(0, 1 / RPS - (time.time() - t)))
        with log.open("a") as f:
            f.write(json.dumps({"phase": phase, "start": start, "end": time.time()}) + "\n")
        print(f"{phase:8s} {dur:>4s} s  codes HTTP : {codes}", flush=True)
