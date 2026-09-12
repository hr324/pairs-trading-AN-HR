from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class PairNet:
    """MLP estimating P(mean reversion within the configured horizon)."""

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        alpha: float = 1e-4,
        max_iter: int = 400,
        random_state: int = 42,
    ):
        self.model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=hidden_layer_sizes,
                        alpha=alpha,
                        max_iter=max_iter,
                        random_state=random_state,
                        early_stopping=True,
                    ),
                ),
            ]
        )
        self._fitted = False

    def fit(self, X, y) -> "PairNet":
        y_arr = np.asarray(y)
        if len(np.unique(y_arr)) < 2:
            raise ValueError("PairNet needs both reverting and non-reverting examples.")
        self.model.fit(X, y_arr)
        self._fitted = True
        return self

    def predict_proba(self, X) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict_proba().")
        return self.model.predict_proba(X)[:, 1]
