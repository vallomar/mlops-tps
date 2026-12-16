# tests/test_performance.py — test bloquant : seuils de performance
from src.model import MIN_ACCURACY, MIN_F1
from src.train import train_and_evaluate


def test_minimum_performance():
    _, metrics = train_and_evaluate()
    assert metrics["accuracy"] >= MIN_ACCURACY, metrics
    assert metrics["f1_score"] >= MIN_F1, metrics


def test_model_beats_naive_baseline():
    """Le modèle doit faire nettement mieux qu'un classifieur qui prédit toujours la classe majoritaire."""
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import accuracy_score
    from src.model import get_data_split

    X_train, X_test, y_train, y_test = get_data_split()
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_acc = accuracy_score(y_test, baseline.predict(X_test))
    _, metrics = train_and_evaluate()
    assert metrics["accuracy"] >= baseline_acc + 0.20, (metrics["accuracy"], baseline_acc)
