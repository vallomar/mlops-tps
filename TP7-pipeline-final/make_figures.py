"""TP7 : déroulé réel des 4 scénarios (proofs/demo_runs.json). Usage : python make_figures.py"""
import json
import sys

sys.path.insert(0, "../tools")
from style import BAD, BLUE, GOOD, MUTED, plt, save

runs = json.load(open("proofs/demo_runs.json"))
steps = ["dvc repro", "validation", "registre", "déploiement", "smoke tests", "rollback"]
fig, ax = plt.subplots(figsize=(13, 4.2))
for i, r in enumerate(runs):
    got = {s["name"]: s for s in r["steps"]}
    for j, n in enumerate(steps):
        s = got.get(n)
        c = "#ececec" if s is None else BAD if s["status"] == "KO" else BLUE if n == "rollback" else GOOD
        ax.barh(i, .96, left=j, height=.86, color=c)
        txt = ("non requis" if n == "rollback" else "non exécuté") if s is None else (
            ("✗ refusé" if n == "validation" else "✗ échec") if s["status"] == "KO" else "↩ version " + r["champion"] if n == "rollback" else "✓")
        ax.text(j + .48, i - (.12 if s else 0), txt, ha="center", va="center", color=MUTED if s is None else "white", fontweight="bold")
        if s: ax.text(j + .48, i + .22, f"{s['seconds']:.1f} s", ha="center", va="center", color="white", fontsize=9)
    ax.text(6.08, i, f"version {r['champion']}", va="center", fontweight="bold")
ax.set(xticks=[k + .48 for k in range(6)] + [6.35], xticklabels=steps + ["en production"], yticks=range(len(runs)),
       yticklabels=[r["label"] for r in runs], xlim=(0, 6.8), title="Un mauvais modèle n'atteint jamais durablement la production")
ax.invert_yaxis(); ax.xaxis.tick_top(); ax.grid(False); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
save(fig, "figures/scenarios_pipeline.png")
