"""Linear probes for the label on residual-stream activations, one per layer."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_probe(x: np.ndarray, y: np.ndarray, c: float, seed: int) -> Pipeline:
    """Standardised features + L2 logistic regression with inverse strength `c`."""
    probe = make_pipeline(
        StandardScaler(), LogisticRegression(C=c, max_iter=5000, random_state=seed)
    )
    return probe.fit(x, y)


def fit_by_layer(acts: np.ndarray, y: np.ndarray, c: float, seed: int) -> list[Pipeline]:
    """One probe per layer of (items, layers, hidden) activations."""
    return [fit_probe(acts[:, layer], y, c, seed) for layer in range(acts.shape[1])]


def predict_by_layer(probes: list[Pipeline], acts: np.ndarray) -> np.ndarray:
    """Each layer's probe applied to its layer: (layers, items)."""
    return np.stack([probe.predict(acts[:, layer]) for layer, probe in enumerate(probes)])
