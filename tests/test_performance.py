# tests/test_performance.py — test bloquant : seuils de performance
from src.model import MIN_ACCURACY, MIN_F1
from src.train import train_and_evaluate


def test_minimum_performance():
    _, metrics = train_and_evaluate()
    assert metrics["accuracy"] >= MIN_ACCURACY, metrics
    assert metrics["f1_score"] >= MIN_F1, metrics
