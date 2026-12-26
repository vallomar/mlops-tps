"""Grille de contrôle qualité exécutable (livrable du cours 3), appliquée à Breast Cancer Wisconsin.

Chaque contrôle renvoie le nombre de violations. Un contrôle « bloquant » en échec arrête l'entraînement.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score

SCHEMA = [*load_breast_cancer().feature_names, "target"]
MAX_MISSING = 0.01


@dataclass
class Check:
    categorie: str
    regle: str
    bloquant: bool
    violations: Callable[[pd.DataFrame], int]


def num(df):
    """Variables attendues par le schéma, converties en nombres."""
    return df[[c for c in SCHEMA[:-1] if c in df]].apply(pd.to_numeric, errors="coerce")


def col(df, c):
    return pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)


def outliers(df, k=5.0):
    """Écart à la médiane en unités de MAD, sur l'échelle log (variables positives et asymétriques)."""
    x = np.log1p(num(df).clip(lower=0))
    mad = (x - x.median()).abs().median() * 1.4826
    return int((((x - x.median()).abs() / mad) > k).any(axis=1).sum())


def leaks(df):
    """Variables qui séparent presque parfaitement la cible à elles seules : fuite probable."""
    d = df.drop(columns="target").select_dtypes("number")  # y compris les colonnes hors schéma
    return sum(max(a := roc_auc_score(df.target[s.notna()], s.dropna()), 1 - a) > 0.99 for _, s in d.items() if s.notna().any())


CHECKS = [
    Check("Schéma", "31 colonnes attendues, ni plus ni moins", True, lambda d: len(set(d.columns) ^ set(SCHEMA))),
    Check("Schéma", "Toutes les colonnes sont numériques", True, lambda d: sum(not pd.api.types.is_numeric_dtype(t) for t in d.dtypes)),
    Check("Complétude", f"Moins de {MAX_MISSING:.0%} de valeurs manquantes par variable", True, lambda d: int((d.isna().mean() > MAX_MISSING).sum())),
    Check("Unicité", "Aucune ligne dupliquée", True, lambda d: int(d.duplicated().sum())),
    Check("Validité", "Aucune mesure négative", True, lambda d: int((num(d) < 0).any(axis=1).sum())),
    Check("Validité", "Cible dans {0, 1}", True, lambda d: int((~d.target.isin([0, 1])).sum())),
    Check("Cohérence", "« worst radius » ≥ « mean radius »", True, lambda d: int((col(d, "worst radius") < col(d, "mean radius")).sum())),
    Check("Cohérence", "Périmètre ≈ 2π × rayon (± 25 %)", True, lambda d: int(((col(d, "mean perimeter") / (2 * np.pi * col(d, "mean radius")) - 1).abs() > .25).sum())),
    Check("Anomalies", "Valeurs extrêmes (> 5 MAD, échelle log) à examiner", False, outliers),
    Check("Leakage", "Aucune variable seule avec AUC > 0,99", True, leaks),
    Check("Échantillonnage", "Classe minoritaire ≥ 20 %", True, lambda d: int(d.target.value_counts(normalize=True).min() < .2)),
]


def run(df):
    rows = [{"catégorie": c.categorie, "contrôle": c.regle, "niveau": "bloquant" if c.bloquant else "alerte",
             "violations": c.violations(df)} for c in CHECKS]
    r = pd.DataFrame(rows)
    r["résultat"] = np.where(r.violations == 0, "OK", np.where(r.niveau == "bloquant", "BLOQUÉ", "À EXAMINER"))
    return r


def corrupt(df, seed=0):
    """Injecte des défauts réalistes et connus dans une copie."""
    g, d = np.random.default_rng(seed), df.copy()
    idx = g.permutation(len(d))
    d.loc[idx[:28], "mean texture"] = np.nan                                      # capteur en panne (5 %)
    d.loc[idx[30:40], "mean radius"] /= 10                                        # erreur d'unité
    a = idx[50:58]
    d.loc[a, ["mean radius", "worst radius"]] = d.loc[a, ["worst radius", "mean radius"]].values  # colonnes inversées
    d.loc[idx[60:63], "mean area"] *= -1                                          # signe erroné
    d["code_traitement"] = d.target * 10 + g.normal(0, .5, len(d))                # connu APRÈS le diagnostic : fuite
    return pd.concat([d, d.iloc[idx[100:112]]], ignore_index=True)                # double ingestion d'un lot
