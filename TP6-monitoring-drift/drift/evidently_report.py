"""Rapport Evidently AI (HTML interactif) sur les données de l'énoncé. Usage : python -m drift.evidently_report"""
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ref, cur = pd.read_csv("data/reference.csv"), pd.read_csv("data/production.csv")
res = Report([DataDriftPreset()]).run(cur, ref)
res.save_html("reports/evidently_drift.html")
for m in res.dict()["metrics"]:
    print(m.get("metric_name", m.get("metric_id")), "->", m["value"])
