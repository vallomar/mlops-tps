"""TP4 : état du registre et historique de l'alias champion, lus dans mlflow.db. Usage : python make_figures.py"""
import shutil
import sys
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

sys.path.insert(0, "../tools")
from style import BAD, BLUE, GOOD, INK, MUTED, ORANGE, plt, save

NAME = "BreastCancerClassifier"
with tempfile.TemporaryDirectory() as t:  # lecture sur une copie : le registre versionné n'est pas modifié
    shutil.copy("mlflow.db", t)
    mlflow.set_tracking_uri(f"sqlite:///{t}/mlflow.db")
    c = MlflowClient()
    aliases = c.get_registered_model(NAME).aliases
    rows = []
    for v in sorted(c.search_model_versions(f"name='{NAME}'"), key=lambda v: int(v.version)):
        r = c.get_run(v.run_id)
        rows.append((v.version, r.data.params["C"], r.data.metrics["accuracy"], r.data.metrics["f1_score"],
                     v.tags.get("validation_status"), [a for a, n in aliases.items() if str(n) == str(v.version)]))

fig, ax = plt.subplots(figsize=(9.5, 4.4))
for i, (v, C, acc, f1, st, al) in enumerate(rows):
    for dx, val, col, lab in ((-.17, acc, BLUE, "Accuracy"), (.17, f1, ORANGE, "F1")):
        b = ax.bar(i + dx, val, .31, color=col, label=lab if i == 0 else None)
        ax.bar_label(b, fmt="%.3f", padding=2, color=INK, fontsize=9)
    ok = st == "passed"
    ax.text(i, 1.09, ("✓ validée" if ok else "✗ rejetée") + (f"  @{' @'.join(al)}" if al else ""),
            ha="center", color=GOOD if ok else BAD, fontweight="bold")
ax.axhline(.9, color=MUTED, ls="--", lw=1.2); ax.text(2.42, .925, "seuil 0,90", color=MUTED, fontsize=9)
ax.set(xticks=range(len(rows)), xticklabels=[f"Version {r[0]}\nC = {r[1]}" for r in rows], xlim=(-.5, 2.8),
       ylim=(0, 1.18), ylabel="Score (test)", title="La version 2 échoue à la validation et n'obtient aucun alias")
ax.grid(axis="x", visible=False); ax.legend(loc="lower right")
save(fig, "figures/versions_validation.png")
