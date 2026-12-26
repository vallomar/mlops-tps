import numpy as np
import pytest

from src import stages
from src.registry import gate

RULES = {"min_f1": .9, "min_accuracy": .9, "max_regression": .005}


@pytest.fixture(scope="module")
def df():
    return stages.load_data()


def test_donnees_valides(df):
    assert all(stages.check_quality(df).values())


@pytest.mark.parametrize("abimer, controle", [
    (lambda d: d.drop(columns="mean radius"), "schéma : 30 variables + cible"),
    (lambda d: d.assign(**{"mean radius": np.nan}), "aucune valeur manquante"),
    (lambda d: d.assign(**{"mean radius": -1.0}), "aucune mesure négative"),
    (lambda d: d.assign(target=1), "cible binaire"),
    (lambda d: d._append(d.iloc[0]) if hasattr(d, "_append") else d.iloc[[0, *range(len(d))]], "aucun doublon"),
])
def test_donnees_abimees_refusees(df, abimer, controle):
    assert not stages.check_quality(abimer(df.copy()))[controle]


def test_split_reproductible_et_sans_fuite(df):
    a, b = stages.prepare_data(df, .2, 42)
    c, _ = stages.prepare_data(df, .2, 42)
    assert a.index.equals(c.index)
    assert not set(a.index) & set(b.index)


def test_performance_du_modele(df):
    tr, te = stages.prepare_data(df, .2, 42)
    m = stages.evaluate_model(stages.train_model(tr, 1.0, 1000, 30), te, 30)
    assert m["f1"] >= .9 and m["accuracy"] >= .9


@pytest.mark.parametrize("f1, acc, champion, accepte", [
    (.98, .98, None, True), (.98, .98, .982, True), (.89, .95, None, False), (.95, .89, None, False), (.95, .95, .98, False)])
def test_validation_avant_promotion(f1, acc, champion, accepte):
    assert (gate({"f1": f1, "accuracy": acc}, RULES, champion) == []) is accepte
