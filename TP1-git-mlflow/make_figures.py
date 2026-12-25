"""TP1 : courbes d'analyse du modèle de référence. Usage : python make_figures.py"""
import sys

import numpy as np

sys.path.insert(0, "../tools")
from style import BLUE, INK, MUTED, ORANGE, plt, save
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, learning_curve, validation_curve

from src.data import load_data, split
from src.model import build_model

X, y = load_data()
Xtr, Xte, ytr, yte = split(X, y, 0.2, 42)
model = build_model(1.0, 1000, 42).fit(Xtr, ytr)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)


def band(ax, x, s, color, label):
    m, sd = s.mean(1), s.std(1)
    ax.plot(x, m, color=color, label=label, marker="o", ms=4)
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=.15, lw=0)
    return m


# 1. Courbe de validation : le choix de C se fait sur le TRAIN uniquement (validation croisée)
Cs = np.logspace(-4, 3, 15)
tr, va = validation_curve(build_model(1.0, 5000, 42), Xtr, ytr, param_name="classifier__C",
                          param_range=Cs, cv=cv, scoring="f1", n_jobs=2)
fig, ax = plt.subplots(figsize=(9, 4.2))
band(ax, Cs, tr, ORANGE, "Entraînement")
m = band(ax, Cs, va, BLUE, "Validation croisée (5 × 5 plis)")
b = int(m.argmax())
ax.axvline(1.0, color=MUTED, ls="--", lw=1)
ax.text(1.2, .90, "C = 1 (retenu)", color=MUTED)
ax.set(xscale="log", xlabel="C (inverse de la régularisation)", ylabel="F1",
       title="C trop petit sous-apprend, C trop grand sur-apprend")
ax.legend(loc="lower right")
save(fig, "figures/courbe_validation_C.png")
i1 = int(np.abs(np.log10(Cs)).argmin())
print(f"meilleur C en CV = {Cs[b]:.3g} (F1 {m[b]:.4f} ± {va[b].std():.4f}) ; C={Cs[i1]:.3g} : F1 {m[i1]:.4f}")

# 2. Courbe d'apprentissage
n, tr, va = learning_curve(build_model(1.0, 1000, 42), Xtr, ytr, cv=cv, scoring="f1",
                           train_sizes=np.linspace(.1, 1, 10), n_jobs=2)
fig, ax = plt.subplots(figsize=(9, 4.2))
band(ax, n, tr, ORANGE, "Entraînement")
v = band(ax, n, va, BLUE, "Validation croisée")
ax.set(xlabel="Nombre d'exemples d'entraînement", ylabel="F1",
       title="La validation plafonne vers F1 = 0,98 : plus de données aideraient peu")
ax.legend(loc="lower right")
save(fig, "figures/courbe_apprentissage.png")
print("apprentissage : F1 validation", v.round(4))

# 3. ROC, précision-rappel, matrice de confusion (jeu de test)
p = model.predict_proba(Xte)[:, 1]
fpr, tpr, _ = roc_curve(yte, p)
pr, rc, _ = precision_recall_curve(yte, p)
cm = confusion_matrix(yte, model.predict(Xte))
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
ax[0].plot(fpr, tpr, color=BLUE)
ax[0].plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
ax[0].text(.45, .3, f"AUC = {auc(fpr, tpr):.4f}", color=INK)
ax[0].set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="Courbe ROC (test)")
ax[1].plot(rc, pr, color=BLUE)
ax[1].text(.1, .75, f"AP = {average_precision_score(yte, p):.4f}", color=INK)
ax[1].set(xlabel="Rappel", ylabel="Précision", ylim=(.6, 1.02), title="Précision-rappel (test)")
ax[2].imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.2)
for (i, j), k in np.ndenumerate(cm):
    ax[2].text(j, i, k, ha="center", va="center", fontsize=16, color="white" if k > 40 else INK)
ax[2].grid(False)
ax[2].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["maligne", "bénigne"],
          yticklabels=["maligne", "bénigne"], xlabel="Prédit", ylabel="Réel",
          title="Matrice de confusion (test)")
save(fig, "figures/evaluation_test.png")
print("confusion", cm.tolist(), "AUC", auc(fpr, tpr))

# 4. Coefficients
co = model[-1].coef_[0]
o = np.abs(co).argsort()[-12:]
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.barh(X.columns[o], co[o], height=.65, color=[BLUE if c > 0 else ORANGE for c in co[o]])
ax.axvline(0, color=MUTED, lw=1)
ax.grid(axis="y", visible=False)
ax.set(xlabel="Coefficient (variables standardisées) :  ← vers « maligne »     vers « bénigne » →",
       title="Les 12 variables les plus influentes")
save(fig, "figures/coefficients.png")
