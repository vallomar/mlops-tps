"""TP2, étape 8 : rejoue les 3 expériences de reproductibilité dans une COPIE du projet,
mesure les étapes réellement exécutées, puis trace les figures. Usage : python experiences.py"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
STAGES = ["prepare", "train", "evaluate"]
os.environ.update(DVC_NO_ANALYTICS="1", PYTHONWARNINGS="ignore")


def sh(cmd, cwd):
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)
    out = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)
    return "\n".join(l for l in out.splitlines() if l.strip() and "\r" not in l and "%|" not in l)


def repro(cwd):
    t = time.perf_counter()
    out = sh("dvc repro", cwd)
    d = time.perf_counter() - t
    state = {}
    for s in STAGES:
        if f"Running stage '{s}'" in out:
            state[s] = "exécutée"
        elif re.search(rf"Stage '{s}' is cached", out):
            state[s] = "cache"
        else:
            state[s] = "ignorée"
    return out, d, state


def set_c(cwd, c):
    f = Path(cwd, "params.yaml")
    p = yaml.safe_load(f.read_text())
    p["train"]["C"] = c
    f.write_text(yaml.safe_dump(p, sort_keys=False))


def main():
    log, rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp, "p")
        shutil.copytree(HERE, w, ignore=shutil.ignore_patterns(
            ".dvc", "dvc.lock", "*.csv", "*.joblib", "figures", "proofs", "*.ipynb", "reports"))
        sh("git init -q && dvc init -q && git add -A && "
           "git -c user.name=tp2 -c user.email=tp2@local commit -qm init", w)
        plan = [("1. Exécution initiale", 1.0), ("2. Relance sans changement", 1.0),
                ("3. train.C = 0.1", 0.1), ("4. Retour à C = 1.0", 1.0)]
        for name, c in plan:
            if yaml.safe_load((w / "params.yaml").read_text())["train"]["C"] != c:
                set_c(w, c)
            out, d, st = repro(w)
            m = json.loads((w / "reports/metrics.json").read_text())
            rows.append(dict(nom=name, C=c, duree=d, etapes=st, **m))
            log += [f"### {name}", "$ dvc repro", out, f"(durée {d:.1f} s ; F1 = {m['f1_score']:.4f})", ""]
            print(name, f"{d:.1f}s", st, round(m["f1_score"], 4))
        log += ["$ dvc dag", sh("dvc dag", w), "", "$ dvc metrics show", sh("dvc metrics show", w)]
    (HERE / "proofs").mkdir(exist_ok=True)
    (HERE / "proofs/experiences_dvc.txt").write_text("\n".join(log) + "\n")
    (HERE / "proofs/experiences.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    figures(rows)


def figures(rows):
    sys.path.insert(0, str(HERE.parent / "tools"))
    from style import AQUA, BLUE, INK, MUTED, plt, save
    colors = {"exécutée": BLUE, "cache": AQUA, "ignorée": "#ececec"}
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    for i, r in enumerate(rows):
        for j, s in enumerate(STAGES):
            v = r["etapes"][s]
            ax.barh(i, .97, left=j, height=.88, color=colors[v])
            ax.text(j + .485, i, v, ha="center", va="center",
                    color=MUTED if v == "ignorée" else "white" if v == "exécutée" else INK, fontweight="bold")
        ax.text(3.08, i, f"{r['duree']:.1f} s    F1 = {r['f1_score']:.4f}", va="center")
    ax.set(xticks=[.485, 1.485, 2.485], xticklabels=STAGES, yticks=range(len(rows)),
           yticklabels=[r["nom"] for r in rows], xlim=(0, 4.1),
           title="DVC ne réexécute que les étapes touchées par le changement")
    ax.invert_yaxis(); ax.xaxis.tick_top(); ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, HERE / "figures/etapes_executees.png")


if __name__ == "__main__":
    main()
