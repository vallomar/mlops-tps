"""TP6 : séries réellement collectées par Prometheus pendant le scénario de trafic.

python make_figures.py --export   # relit Prometheus (localhost:9090) puis trace
python make_figures.py            # retrace depuis proofs/prometheus_series.json
"""
import json
import sys
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, "../tools")
from style import AQUA, BAD, BLUE, INK, MUTED, ORANGE, plt, save

Q = {"req": 'sum(rate(api_requests_total{endpoint="/predict"}[30s])) by (status)',
     "p95": 'histogram_quantile(0.95, sum(rate(api_request_duration_seconds_bucket{endpoint="/predict"}[30s])) by (le)) * 1000',
     "drift": "data_drift_feature_ratio * 100",
     "pred": "sum(rate(model_predictions_total[30s])) by (label)",
     "alerts": 'ALERTS{alertstate="firing"}', "up": 'up{job="ml-inference-api"}'}
F = Path("proofs/prometheus_series.json")
phases = [json.loads(l) for l in Path("proofs/phases.jsonl").read_text().splitlines()]
t0, t1 = phases[0]["start"], phases[-1]["end"]
if "--export" in sys.argv:
    out = {k: [{"metric": r["metric"], "values": r["values"]} for r in httpx.get("http://localhost:9090/api/v1/query_range",
               params=dict(query=q, start=t0, end=t1, step=5)).json()["data"]["result"]] for k, q in Q.items()}
    F.write_text(json.dumps(out))
d = json.loads(F.read_text())


def xy(s):
    a = np.array([[float(t) - t0, float(v)] for t, v in s["values"]])
    cut = np.where(np.diff(a[:, 0]) > 6)[0] + 1  # ne pas relier de part et d'autre d'une coupure
    return np.insert(a[:, 0], cut, np.nan) / 60, np.insert(a[:, 1], cut, np.nan)


fig, ax = plt.subplots(5, 1, figsize=(12, 12), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1, 1, 1.05]))
for s in d["req"]:
    st = s["metric"]["status"]; ax[0].plot(*xy(s), color={"200": BLUE, "422": ORANGE}.get(st, BAD), label=f"HTTP {st}")
ax[0].set(ylabel="req / s", title="Trafic sur /predict")
for s in d["p95"]: ax[1].plot(*xy(s), color=BLUE)
ax[1].set(ylabel="ms", title="Latence P95", ylim=(0, None))
for s in d["pred"]:
    lab = s["metric"]["label"]; ax[2].plot(*xy(s), color=ORANGE if lab == "malignant" else AQUA, label=lab)
ax[2].set(ylabel="prédictions / s", title="Classes prédites")
for s in d["drift"]: ax[3].plot(*xy(s), color=BLUE)
ax[3].axhline(20, color=MUTED, ls="--", lw=1.2); ax[3].text(0, 21, "seuil d'alerte 20 %", color=MUTED, fontsize=9)
ax[3].set(ylabel="%", title="Variables en dérive (fenêtre de 200 requêtes)", ylim=(-1, 48))
names = ["DeriveDesDonnees", "EntreesInvalides", "ApiIndisponible"]
for s in d["alerts"]:
    n = s["metric"]["alertname"]
    if n not in names: names.append(n)
    x = (np.array([float(t) for t, _ in s["values"]]) - t0) / 60
    ax[4].barh([names.index(n)] * len(x), 5 / 60 * 1.05, left=x, height=.55, color=BAD)
ax[4].set(yticks=range(len(names)), yticklabels=names, ylim=(len(names) - .4, -.6), xlabel="Minutes depuis le début du scénario", title="Alertes actives (firing)")
ph = phases + [{"phase": "API arrêtée", "start": phases[-2]["end"], "end": phases[-1]["start"]}]
fr = {"normal": "trafic normal", "drift": "dérive", "invalid": "30 % d'entrées invalides"}
merged = {}
for p in ph:  # une même phase peut avoir été lancée en deux commandes consécutives
    k = p["phase"] if p["phase"] != "normal" else f"normal{p['start']}"
    m = merged.setdefault(k, [p["start"], p["end"]])
    m[1] = max(m[1], p["end"])
for i, (k, (a, b)) in enumerate(merged.items()):
    a, b = (a - t0) / 60, (b - t0) / 60
    for x in ax:
        if not k.startswith("normal"):
            x.axvspan(a, b, color={"invalid": "#f6f6f6"}.get(k, "#ececec"), lw=0, zorder=0)
    n = "normal" if k.startswith("normal") else k
    ax[0].text((a + b) / 2, 11.6, fr.get(n, n), ha="center", va="top", color=INK, fontsize=9.5, fontweight="bold")
ax[0].set_ylim(0, 12)
for x in (ax[0], ax[2]):
    x.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3)
save(fig, "figures/scenario_monitoring.png")
