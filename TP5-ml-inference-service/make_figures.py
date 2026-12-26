"""TP5 : distribution des latences mesurées par scripts/check_service.py. Usage : python make_figures.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "../tools")
from style import AQUA, BLUE, INK, MUTED, ORANGE, plt, save

d = json.loads(Path("proofs/latence_local.json").read_text())
X, y = load_breast_cancer(return_X_y=True)
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
direct = []
for i in range(530):
    t = time.perf_counter(); m.predict_proba(X[[i % 569]]); direct.append((time.perf_counter() - t) * 1e3)
direct = np.array(direct[30:])

fig, ax = plt.subplots(figsize=(9.5, 4.3))
series = [("Appel direct (notebook)", direct, MUTED)] + [
    (f"API, {k} client{'s' if k != '1' else ''}", np.array(v["latences_ms"]), c)
    for (k, v), c in zip(d.items(), (BLUE, ORANGE, AQUA))]
for name, v, c in series:
    v = np.sort(v)
    ax.plot(v, np.arange(1, len(v) + 1) / len(v) * 100, color=c, label=f"{name} : médiane {np.median(v):.2f} ms")
ax.axhline(95, color=MUTED, ls=":", lw=1); ax.text(130, 92, "P95", color=MUTED, fontsize=9, ha="right", va="top")
ax.set(xscale="log", xlabel="Latence d'une prédiction (ms, échelle log)", ylabel="% des requêtes servies",
       ylim=(0, 102), title="L'appel HTTP et la concurrence coûtent plus que le modèle lui-même")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2)
save(fig, "figures/latence_cdf.png")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
k = list(d); p = np.array([[np.percentile(d[i]["latences_ms"], q) for q in (50, 95, 99)] for i in k])
for j, (n, c) in enumerate(zip(("Médiane", "P95", "P99"), (BLUE, ORANGE, AQUA))):
    b = ax[0].bar(np.arange(3) + (j - 1) * .27, p[:, j], .24, color=c, label=n)
    ax[0].bar_label(b, fmt="%.0f", padding=2, color=INK, fontsize=9)
ax[0].set(xticks=range(3), xticklabels=k, xlabel="Clients simultanés", ylabel="ms", title="Latence")
ax[0].legend()
b = ax[1].bar(range(3), [d[i]["debit"] for i in k], .5, color=BLUE)
ax[1].bar_label(b, fmt="%.0f", padding=2, color=INK)
ax[1].set(xticks=range(3), xticklabels=k, xlabel="Clients simultanés", ylabel="requêtes / s", title="Débit")
for a in ax: a.grid(axis="x", visible=False)
save(fig, "figures/latence_debit.png")
print("direct médiane", np.median(direct))
