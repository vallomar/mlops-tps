"""TP3 : prouver que les tests détectent de vraies fautes.

Chaque faute est injectée dans une COPIE du projet, puis pytest est exécuté réellement.
Usage : python fault_injection.py
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAULTS = {
    "Code d'origine": None,
    "Régularisation extrême (C = 0,0001)": ("LogisticRegression(max_iter=1000,", "LogisticRegression(C=0.0001, max_iter=1000,"),
    "Étiquettes d'entraînement permutées": (
        "    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)",
        "    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n"
        "    import numpy as np\n    return a, b, np.random.default_rng(0).permutation(c), d"),
    "Une colonne supprimée": ("return dataset.data, dataset.target", "return dataset.data[:, :29], dataset.target"),
    "Valeurs manquantes (NaN)": (
        "    return dataset.data, dataset.target",
        "    dataset.data[0, 0] = float('nan')\n    return dataset.data, dataset.target"),
    "Split non stratifié, trié par classe": (
        "    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)",
        "    o = y.argsort(kind='stable')\n    return train_test_split(X[o], y[o], test_size=0.2, shuffle=False)"),
}


def run(fault):
    with tempfile.TemporaryDirectory() as t:
        w = Path(t, "p")
        shutil.copytree(HERE, w, ignore=shutil.ignore_patterns("*.ipynb", "figures", "proofs", "__pycache__", ".pytest_cache"))
        if fault:
            f = w / "src/model.py"
            s = f.read_text()
            assert fault[0] in s, "motif introuvable"
            f.write_text(s.replace(*fault))
        r = subprocess.run([sys.executable, "-m", "pytest", "-v", "--tb=line", "-p", "no:cacheprovider"],
                           cwd=w, capture_output=True, text=True)
    res = {}
    for f, t_, s in re.findall(r"tests/test_(\w+)\.py::(\w+) (PASSED|FAILED|ERROR)", r.stdout):
        res[f"{f} · {t_.removeprefix('test_')}"] = s == "PASSED"
    return res, r.returncode, r.stdout


def main():
    allr, log = {}, []
    for name, fault in FAULTS.items():
        res, rc, out = run(fault)
        allr[name] = res
        log.append(f"{name:40s} {sum(res.values())}/{len(res)} tests OK   -> CI {'OK' if rc == 0 else 'BLOQUÉE'}")
        print(log[-1])
        if fault is None:
            (HERE / "proofs").mkdir(exist_ok=True)
            (HERE / "proofs/pytest_local.txt").write_text(
                "$ pytest -v\n" + "\n".join(l for l in out.splitlines() if "::" in l or "passed" in l) + "\n")
    (HERE / "proofs/fault_injection.txt").write_text("$ python fault_injection.py\n" + "\n".join(log) + "\n")
    (HERE / "proofs/fault_injection.json").write_text(json.dumps(allr, indent=1, ensure_ascii=False))
    figures(allr)


def figures(allr):
    sys.path.insert(0, str(HERE.parent / "tools"))
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    from style import BAD, BLUE, GOOD, MUTED, ORANGE, plt, save

    from src.model import build_model, get_data_split

    tests = list(allr["Code d'origine"])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, r in enumerate(allr.values()):
        for j, t in enumerate(tests):
            ok = r.get(t, False)
            ax.barh(i, .95, left=j, height=.9, color="#e3f5e6" if ok else BAD)
            ax.text(j + .475, i, "✓" if ok else "✗", ha="center", va="center", fontsize=13,
                    color=GOOD if ok else "white", fontweight="bold")
    ax.set(xticks=np.arange(len(tests)) + .475, yticks=range(len(allr)), yticklabels=list(allr), xlim=(0, len(tests)))
    ax.set_xticklabels([t.replace(" · ", "\n").replace("_", " ") for t in tests], rotation=30, ha="right", fontsize=8.5)
    ax.set_title("Chaque faute injectée est arrêtée par au moins un test")
    ax.invert_yaxis(); ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, HERE / "figures/matrice_fautes_tests.png")

    a, b, c, d = get_data_split()
    Cs = np.logspace(-6, 3, 28)
    acc, f1 = [], []
    for C in Cs:
        p = build_model().set_params(classifier__C=C, classifier__max_iter=5000).fit(a, c).predict(b)
        acc.append(accuracy_score(d, p)); f1.append(f1_score(d, p))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(Cs, acc, color=BLUE, marker="o", ms=4, label="Accuracy")
    ax.plot(Cs, f1, color=ORANGE, marker="o", ms=4, label="F1")
    ax.axhline(.9, color=MUTED, ls="--", lw=1.2)
    ax.text(1.2, .885, "seuil bloquant 0,90", color=MUTED, va="top")
    k = int(np.abs(np.log10(Cs) + 4).argmin())
    ax.annotate("régression testée\ndans la PR (C = 0,0001)", (1e-4, acc[k]), (4e-3, .7), color=MUTED,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set(xscale="log", xlabel="C", ylabel="Score sur le jeu de test", ylim=(.55, 1.02),
           title="Le seuil de performance sépare modèles acceptés et régressions")
    ax.legend(loc="lower right")
    save(fig, HERE / "figures/seuil_performance.png")


if __name__ == "__main__":
    main()
