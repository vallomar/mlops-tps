"""Démonstrations du livrable « conception d'un pipeline » : formats de fichiers et idempotence.

Données SIMULÉES (stations météo fictives de la vallée du fleuve Sénégal). Usage : python etl_demo.py
"""
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "../tools")
from style import BAD, BLUE, GOOD, INK, MUTED, plt, save

STATIONS = ["Rosso", "Boghé", "Kaédi", "Keur Macène"]


def extract(day):
    """Lot quotidien d'une source simulée : 1 mesure / minute / station."""
    g = np.random.default_rng(day.toordinal())
    t = pd.date_range(day, periods=1440, freq="min")
    return pd.concat([pd.DataFrame({"station": s, "ts": t, "temperature": (30 + 6 * np.sin(np.arange(1440) / 229) + g.normal(0, .5, 1440)).round(2),
                                    "humidite": g.normal(45, 8, 1440).clip(5, 100).round(1), "pluie_mm": (g.random(1440) < .01) * g.gamma(2, 1, 1440).round(2)})
                      for s in STATIONS], ignore_index=True)


def transform(df):
    bad = ~df.temperature.between(-5, 60) | ~df.humidite.between(0, 100) | (df.pluie_mm < 0)
    return (df[~bad].assign(jour=df.ts.dt.strftime("%Y-%m-%d")).groupby(["station", "jour"], as_index=False)
            .agg(temp_moy=("temperature", "mean"), temp_max=("temperature", "max"), humidite_moy=("humidite", "mean"), pluie_mm=("pluie_mm", "sum")))


def load(con, df, idempotent):
    con.execute("CREATE TABLE IF NOT EXISTS climat (station TEXT, jour TEXT, temp_moy REAL, temp_max REAL, humidite_moy REAL, pluie_mm REAL"
                + (", PRIMARY KEY (station, jour))" if idempotent else ")"))
    con.executemany(f"INSERT {'OR REPLACE ' if idempotent else ''}INTO climat VALUES (?,?,?,?,?,?)", df.itertuples(index=False, name=None))
    con.commit()


def best(f, n=5):
    r = []
    for _ in range(n):
        t = time.perf_counter(); f(); r.append(time.perf_counter() - t)
    return min(r) * 1000


days = pd.date_range("2026-01-01", periods=60)
raw = pd.concat([extract(d) for d in days], ignore_index=True)
print(f"{len(raw):,} lignes brutes".replace(",", " "))
F = {}
with tempfile.TemporaryDirectory() as t:
    p = {k: Path(t, "x." + k) for k in ("csv", "json", "parquet")}
    W = {"csv": lambda: raw.to_csv(p["csv"], index=False), "json": lambda: raw.to_json(p["json"], orient="records", lines=True, date_format="iso"),
         "parquet": lambda: raw.to_parquet(p["parquet"], index=False)}
    R = {"csv": lambda: pd.read_csv(p["csv"], parse_dates=["ts"]), "json": lambda: pd.read_json(p["json"], lines=True), "parquet": lambda: pd.read_parquet(p["parquet"])}
    R1 = {"csv": lambda: pd.read_csv(p["csv"], usecols=["temperature"]), "json": lambda: pd.read_json(p["json"], lines=True)["temperature"],
          "parquet": lambda: pd.read_parquet(p["parquet"], columns=["temperature"])}
    for k in p:
        F[k] = dict(ecriture_ms=best(W[k], 2), lecture_ms=best(R[k], 3), une_colonne_ms=best(R1[k], 3), taille_mo=p[k].stat().st_size / 1e6)
        print(k, {a: round(b, 1) for a, b in F[k].items()})
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a, key, title in zip(ax, ("taille_mo", "lecture_ms", "une_colonne_ms"), ("Taille (Mo)", "Lecture complète (ms)", "Lecture d'une colonne (ms)")):
    v = [F[k][key] for k in F]
    a.bar_label(a.bar([k.upper() if k != "parquet" else "Parquet" for k in F], v, .55, color=[MUTED, MUTED, BLUE]), fmt="%.0f", padding=2, color=INK)
    a.set_title(title); a.grid(axis="x", visible=False)
save(fig, "figures/comparaison_formats.png")

# Idempotence : le lot du 60e jour est relancé 3 fois après un incident
res = {}
for idem in (False, True):
    con, n = sqlite3.connect(":memory:"), []
    for d in days[:10]:
        load(con, transform(extract(d)), idem)
    n.append(con.execute("SELECT count(*) FROM climat").fetchone()[0])
    for _ in range(3):
        load(con, transform(extract(days[9])), idem)
        n.append(con.execute("SELECT count(*) FROM climat").fetchone()[0])
    pluie = con.execute("SELECT sum(pluie_mm) FROM climat").fetchone()[0]
    res["clé (station, jour) + remplacement" if idem else "ajout simple"] = dict(lignes=n, pluie_totale=pluie)
    print("idempotent" if idem else "ajout simple", n, round(pluie, 2))
fig, ax = plt.subplots(figsize=(9, 3.9))
for (k, v), c in zip(res.items(), (BAD, GOOD)):
    ax.plot(range(4), v["lignes"], color=c, marker="o", ms=7)
    ax.text(3.08, v["lignes"][-1], f"{k}\n{v['lignes'][-1]} lignes, pluie {v['pluie_totale']:.0f} mm", va="center")
ax.set(xticks=range(4), xticklabels=["10 jours chargés", "relance 1", "relance 2", "relance 3"], xlim=(-.2, 4.6), ylim=(36, 55), ylabel="Lignes dans la table",
       title="Relancer un lot ne doit rien changer au résultat")
save(fig, "figures/idempotence.png")
json.dump({"lignes_brutes": len(raw), "formats": F, "idempotence": res}, open("proofs/mesures.json", "w"), indent=1, ensure_ascii=False)
