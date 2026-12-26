"""Étapes 4 et 5 du TP : données de référence et données de production dérivées (code de l'énoncé, graine 42)."""
from pathlib import Path

import numpy as np
import pandas as pd


def make_data(n=1000):
    np.random.seed(42)
    reference = pd.DataFrame({"temperature": np.random.normal(28, 3, n), "humidity": np.random.normal(60, 8, n)})
    production = pd.DataFrame({"temperature": np.random.normal(35, 4, n), "humidity": np.random.normal(48, 10, n)})
    return reference, production


if __name__ == "__main__":
    ref, prod = make_data()
    Path("data").mkdir(exist_ok=True)
    ref.to_csv("data/reference.csv", index=False)
    prod.to_csv("data/production.csv", index=False)
    print("Reference means:", ref.mean().round(3).to_dict())
    print("Production means:", prod.mean().round(3).to_dict())
