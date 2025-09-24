"""
Placeholder: a model that predicts near-term reversion probability or expected spread move.
Wire this into the signal layer to gate entries or size positions.
"""
from __future__ import annotations

class PairNet:
    def __init__(self):
        pass

    def fit(self, X, y):
        # TODO: train on spread features, zscore, volatility, regime indicators
        pass

    def predict_proba(self, X):
        # TODO: return probability of mean-reversion within horizon
        return 0.5
