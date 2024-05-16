from __future__ import annotations

import numpy as np

from .base import Forecaster


class RandomWalk(Forecaster):

    name = "Random Walk"

    def fit(self, X, y, returns):
        return self

    def predict(self, X, returns):
        return np.zeros(len(X))


class HistoricalMean(Forecaster):

    name = "Historical Mean"

    def __init__(self, window: int | None = None):
        self.window = window
        self.mean_ = 0.0
