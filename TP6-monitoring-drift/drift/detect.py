"""Étape 6 : comparer référence et production (test KS, PSI, distance de Wasserstein normalisée).

Usage : python -m drift.detect [--reference data/reference.csv] [--production data/production.csv]
Code retour 1 si une dérive est à la fois significative ET d'ampleur importante (utilisable en CI ou en cron).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

ALPHA, PSI_ALERT = 0.05, 0.25  # PSI : < 0,10 stable ; 0,10 à 0,25 à surveiller ; > 0,25 dérive forte


def psi(ref, cur, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1]
    p = np.bincount(np.digitize(ref, edges), minlength=bins) / len(ref)
    q = np.bincount(np.digitize(cur, edges), minlength=bins) / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(((q - p) * np.log(q / p)).sum())


def compare(ref, cur):
    rows = []
    for f in ref.columns:
        ks = ks_2samp(ref[f], cur[f])
        v = psi(ref[f].values, cur[f].values)
        sig = ks.pvalue < ALPHA
        rows.append({"variable": f, "moy_ref": ref[f].mean(), "moy_prod": cur[f].mean(), "KS": ks.statistic,
                     "p_value": ks.pvalue, "PSI": v,
                     "wasserstein/σ": wasserstein_distance(ref[f], cur[f]) / ref[f].std(),
                     "décision": "DÉRIVE" if sig and v > PSI_ALERT else "à surveiller" if sig else "stable"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="data/reference.csv")
    ap.add_argument("--production", default="data/production.csv")
    a = ap.parse_args()
    ref, cur = pd.read_csv(a.reference), pd.read_csv(a.production)
    res = compare(ref, cur)
    for r in res.itertuples():  # sortie demandée par l'énoncé
        print(r.variable)
        print("KS statistic:", round(r.KS, 4))
        print("p-value:", round(r.p_value, 6))
        print("Potential drift detected" if r.p_value < ALPHA else "No significant drift detected")
    print()
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    raise SystemExit(int((res["décision"] == "DÉRIVE").any()))
