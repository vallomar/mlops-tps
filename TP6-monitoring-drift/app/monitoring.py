"""Observabilité : logs JSON, métriques Prometheus et surveillance de la dérive des entrées."""
import json
import logging
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np
from prometheus_client import Counter, Gauge, Histogram
from scipy.stats import ks_2samp

# --- Métriques de service (énoncé) ---------------------------------------------------------------
REQUESTS = Counter("api_requests_total", "Total API requests", ["method", "endpoint", "status"])
LATENCY = Histogram("api_request_duration_seconds", "Request processing duration", ["endpoint"],
                    buckets=(.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1, 2.5))
# --- Métriques du modèle -------------------------------------------------------------------------
MODEL_LOADED = Gauge("model_loaded", "1 si un modèle est chargé, 0 sinon")
PREDICTIONS = Counter("model_predictions_total", "Prédictions par classe", ["label"])
CONFIDENCE = Histogram("model_prediction_confidence", "Probabilité de la classe prédite",
                       buckets=(.5, .6, .7, .8, .9, .95, .99, 1))
# --- Dérive des données --------------------------------------------------------------------------
DRIFT_RATIO = Gauge("data_drift_feature_ratio", "Part des variables en dérive sur la fenêtre glissante")
DRIFT_KS = Gauge("data_drift_ks_statistic", "Statistique KS par variable", ["feature"])
WINDOW_SIZE = Gauge("data_drift_window_size", "Nombre de requêtes dans la fenêtre glissante")


class JsonFormatter(logging.Formatter):
    """Une ligne JSON par événement : directement exploitable par un collecteur de logs."""

    def format(self, record):
        out = {"ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
               "level": record.levelname, "logger": record.name, "message": record.getMessage(),
               **getattr(record, "fields", {})}
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False)


def setup_logging():
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    logger = logging.getLogger("ml-api")
    logger.handlers, logger.propagate = [h], False
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))
    return logger


class DriftMonitor:
    """Compare les dernières requêtes à la référence (données d'entraînement) avec un test KS par variable.

    Le seuil alpha est divisé par le nombre de variables (Bonferroni) : avec 30 tests à 5 %,
    1 ou 2 fausses alertes seraient attendues à chaque calcul.
    """

    def __init__(self, reference, names, window=200, every=25, min_size=100, alpha=0.05):
        self.ref, self.names = np.asarray(reference), list(names)
        self.buf = deque(maxlen=window)
        self.every, self.min_size = every, min_size
        self.alpha = alpha / len(self.names)
        self.n, self.ratio = 0, 0.0
        self.lock = threading.Lock()

    def add(self, row):
        with self.lock:
            self.buf.append(row)
            self.n += 1
            WINDOW_SIZE.set(len(self.buf))
            if self.n % self.every or len(self.buf) < self.min_size:
                return
            cur = np.array(self.buf)
        res = [ks_2samp(self.ref[:, j], cur[:, j]) for j in range(len(self.names))]
        for name, r in zip(self.names, res):
            DRIFT_KS.labels(name).set(r.statistic)
        self.ratio = float(np.mean([r.pvalue < self.alpha for r in res]))
        DRIFT_RATIO.set(self.ratio)
