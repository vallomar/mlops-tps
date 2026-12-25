"""Exécute la grille sur les données saines puis corrompues, et mesure l'effet d'une fuite. Usage : python run_checks.py"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

import quality

sys.path.insert(0, "../tools")
from style import BAD, GOOD, MUTED, ORANGE, BLUE, YELLOW, plt, save

df = load_breast_cancer(as_frame=True).frame
clean, dirty = quality.run(df), quality.run(quality.corrupt(df))
sha = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()
lines = ["$ python run_checks.py", f"Traçabilité : sklearn.load_breast_cancer, {len(df)} lignes, sha256 {sha[:16]}", ""]
for name, r in (("DONNÉES D'ORIGINE", clean), ("COPIE CORROMPUE", dirty)):
    lines.append(f"--- {name} ---")
    lines += [f"{x.résultat:11s} {x.catégorie:16s} {x.contrôle:58s} {x.violations:4d}" for x in r.itertuples()]
    ko = (r.résultat == "BLOQUÉ").sum()
    lines += [f"=> {'entraînement BLOQUÉ, ' + str(ko) + ' contrôles en échec' if ko else 'entraînement autorisé : OK'}", ""]
print("\n".join(lines))
open("proofs/controles_qualite.txt", "w").write("\n".join(lines))

fig, ax = plt.subplots(figsize=(11, 5))
col = {"OK": GOOD, "BLOQUÉ": BAD, "À EXAMINER": YELLOW}
for j, r in enumerate((clean, dirty)):
    for i, x in enumerate(r.itertuples()):
        ax.barh(i, .96, left=j, height=.86, color=col[x.résultat])
        ax.text(j + .48, i, x.résultat.lower() if not x.violations else f"{x.résultat.lower()} : {x.violations}", ha="center", va="center",
                color="#0b0b0b" if x.résultat == "À EXAMINER" else "white", fontweight="bold")
ax.set(yticks=range(len(clean)), yticklabels=[f"{c} · {k}" for c, k in zip(clean.catégorie, clean.contrôle)],
       xticks=[.48, 1.48], xticklabels=["Données d'origine", "Copie corrompue"], title="La grille laisse passer les données saines et bloque la copie corrompue")
ax.invert_yaxis(); ax.xaxis.tick_top(); ax.grid(False); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
save(fig, "figures/grille_qualite.png")

# Fuite par prétraitement : du bruit pur, étiquettes tirées au hasard. Le vrai score attendu est 50 %.
leak, ok = [], []
for s in range(40):
    g = np.random.default_rng(s)
    X, y = g.normal(size=(100, 2000)), g.permutation(np.repeat([0, 1], 50))
    cv = StratifiedKFold(5, shuffle=True, random_state=s)
    leak.append(cross_val_score(LogisticRegression(max_iter=1000), SelectKBest(f_classif, k=20).fit_transform(X, y), y, cv=cv).mean())
    ok.append(cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), X, y, cv=cv).mean())
fig, ax = plt.subplots(figsize=(9, 4))
b = np.linspace(.3, 1, 36)
ax.hist(np.array(ok), b, color=BLUE, alpha=.8, label=f"Sélection dans le pipeline : {np.mean(ok):.0%} en moyenne")
ax.hist(np.array(leak), b, color=ORANGE, alpha=.8, label=f"Sélection AVANT le split : {np.mean(leak):.0%} en moyenne")
ax.axvline(.5, color=MUTED, ls="--", lw=1.2)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set(xlabel="Accuracy en validation croisée sur du bruit pur (hasard = 50 %)", ylabel="Nombre d'essais (sur 40)",
       title="Une fuite fabrique un excellent score là où il n'y a rien à apprendre")
ax.grid(axis="x", visible=False); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
save(fig, "figures/fuite_de_donnees.png")
json.dump({"avec_fuite": np.mean(leak), "sans_fuite": np.mean(ok)}, open("proofs/fuite.json", "w"), indent=1)
print("fuite", np.mean(leak), "sans", np.mean(ok))
