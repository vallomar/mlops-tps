"""Expériences et figures : que vaut une alerte de dérive, et que dit-elle du modèle ?

Usage : python -m drift.experiments
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from drift.detect import compare, psi
from drift.simulate import make_data

sys.path.insert(0, "../tools")
from style import AQUA, BLUE, MUTED, ORANGE, plt, save

out = {}
ref, prod = make_data()

# 1. Distributions et fonctions de répartition (écart maximal = statistique KS)
units = {"temperature": "Température (°C)", "humidity": "Humidité (%)"}
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for i, f in enumerate(ref):
    b = np.histogram_bin_edges(np.r_[ref[f], prod[f]], 40)
    ax[i, 0].hist(ref[f], b, color=BLUE, alpha=.6, label="Référence")
    ax[i, 0].hist(prod[f], b, color=ORANGE, alpha=.6, label="Production (simulée)")
    ax[i, 0].set(xlabel=units[f], ylabel="Effectif", title=f"{units[f].split(' (')[0]} : distributions")
    ax[i, 0].grid(axis="x", visible=False)
    grid = np.sort(np.r_[ref[f], prod[f]])
    F = [np.searchsorted(np.sort(d[f]), grid, "right") / len(d) for d in (ref, prod)]
    k = np.abs(F[0] - F[1]).argmax()
    ax[i, 1].plot(grid, F[0], color=BLUE, label="Référence"); ax[i, 1].plot(grid, F[1], color=ORANGE, label="Production (simulée)")
    ax[i, 1].plot([grid[k]] * 2, [F[0][k], F[1][k]], color="#191919", lw=2, marker="_", ms=10)
    ax[i, 1].text(grid[k], (F[0][k] + F[1][k]) / 2, f"  KS = {abs(F[0][k] - F[1][k]):.3f}", va="center", fontweight="bold",
                  bbox=dict(fc="white", ec="none", alpha=.8, pad=1))
    ax[i, 1].set(xlabel=units[f], ylabel="Répartition cumulée", title="Écart maximal = statistique KS")
ax[0, 0].legend(loc="upper right"); ax[0, 1].legend(loc="lower right")
save(fig, "figures/derive_distributions.png")
out["enonce"] = compare(ref, prod).to_dict("records")

# 2. Limite du test KS : un écart de 0,3 °C, sans intérêt pratique, finit toujours « significatif »
rng = np.random.default_rng(0)
ns = np.unique(np.logspace(2, 5, 13).astype(int))
rate, psis = [], []
for n in ns:
    r = [(rng.normal(28, 3, n), rng.normal(28.3, 3, n)) for _ in range(200)]
    rate.append(np.mean([ks_2samp(a, b, method="asymp").pvalue < .05 for a, b in r]))
    psis.append(np.median([psi(a, b) for a, b in r]))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
ax[0].plot(ns, np.array(rate) * 100, color=BLUE, marker="o", ms=5)
ax[0].set(xscale="log", xlabel="Taille des échantillons", ylabel="% d'alertes (p < 0,05)", ylim=(0, 105),
          title="Test KS : l'alerte dépend du volume")
ax[1].plot(ns, psis, color=ORANGE, marker="o", ms=5)
ax[1].axhline(.25, color=MUTED, ls="--", lw=1.2); ax[1].text(ns[-1], .255, "seuil d'alerte PSI 0,25", color=MUTED, ha="right")
ax[1].set(xscale="log", xlabel="Taille des échantillons", ylabel="PSI médian", ylim=(0, .3), title="PSI : mesure l'ampleur, reste bas")
save(fig, "figures/limite_pvalue.png")
out["limite_pvalue"] = {"n": ns.tolist(), "taux_alerte": rate, "psi": psis}

# 3. Data drift et concept drift sur le modèle réel du module
d = load_breast_cancer(as_frame=True)
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=.2, random_state=42, stratify=d.target)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
size = [c for c in d.data if any(k in c for k in ("radius", "perimeter", "area"))]
texture = [c for c in d.data if any(k in c for k in ("texture", "symmetry", "fractal"))]
alpha = .05 / d.data.shape[1]
ratio = lambda X: np.mean([ks_2samp(Xtr[c], X[c]).pvalue < alpha for c in X])


def shifted(cols, k):
    X = Xte.copy()
    X[cols] += k * Xtr[cols].std()
    return X


levels = np.linspace(0, 3, 13)
res = {}
for name, cols in (("9 variables de taille", size), ("9 variables de texture, symétrie, fractale", texture)):
    res[name] = [(accuracy_score(yte, model.predict(shifted(cols, k))), ratio(shifted(cols, k))) for k in levels]
flips = np.linspace(0, .4, 13)
concept = []
for q in flips:
    accs = []
    for s in range(50):
        g = np.random.default_rng(s)
        accs.append(accuracy_score(np.where(g.random(len(yte)) < q, 1 - yte, yte), model.predict(Xte)))
    concept.append((np.mean(accs), ratio(Xte)))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
for (name, r), c in zip(res.items(), (BLUE, AQUA)):
    a = np.array(r) * 100
    ax[0].plot(levels, a[:, 0], color=c, marker="o", ms=4, label=f"Accuracy, décalage : {name}")
    ax[0].plot(levels, a[:, 1], color=c, ls=":", marker="s", ms=4, label="Variables en dérive (KS)")
a = np.array(concept) * 100
ax[1].plot(flips * 100, a[:, 0], color=BLUE, marker="o", ms=4, label="Accuracy")
ax[1].plot(flips * 100, a[:, 1], color=ORANGE, ls=":", marker="s", ms=4, label="Variables en dérive (KS)")
ax[0].set(xlabel="Décalage des variables (en écarts-types)", ylabel="%", ylim=(-3, 103), title="Data drift : l'effet dépend des variables")
ax[1].set(xlabel="% d'étiquettes dont la règle a changé", title="Concept drift : invisible dans les entrées")
for x in ax: x.legend(loc="upper center", bbox_to_anchor=(.5, -.17), fontsize=9)
save(fig, "figures/derive_vs_performance.png")
out["data_drift"] = {k: [dict(sigma=float(l), accuracy=float(a), ratio=float(r)) for l, (a, r) in zip(levels, v)] for k, v in res.items()}
out["concept_drift"] = [dict(flip=float(q), accuracy=float(a), ratio=float(r)) for q, (a, r) in zip(flips, concept)]
Path("proofs/experiences_derive.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
for k, v in out["data_drift"].items(): print(k, [(r["sigma"], round(r["accuracy"], 3), round(r["ratio"], 2)) for r in v])
print("concept", [(round(r["flip"], 2), round(r["accuracy"], 3), r["ratio"]) for r in out["concept_drift"]])
print("KS n", list(zip(ns.tolist(), rate, np.round(psis, 3))))
