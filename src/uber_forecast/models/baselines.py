"""Naive benchmarks every model has to beat."""

from __future__ import annotations

import numpy as np

from .base import Forecaster


class RandomWalk(Forecaster):
    """Zero expected return, i.e. tomorrow's price equals today's close."""

    name = "Random Walk"

    def fit(self, X, y, returns):
        return self

    def predict(self, X, returns):
        return np.zeros(len(X))


class HistoricalMean(Forecaster):
    """Random walk with drift estimated from the training window."""

    name = "Historical Mean"

    def __init__(self, window: int | None = None):
        self.window = window
        self.mean_ = 0.0

    def fit(self, X, y, returns):
        r = returns.dropna()
        self.mean_ = float(r.iloc[-self.window :].mean() if self.window else r.mean())
        return self

    def predict(self, X, returns):
        return np.full(len(X), self.mean_)


class MovingAverageReturn(Forecaster):
    """Trailing mean of recent returns, a simple momentum rule."""

    def __init__(self, window: int = 21):
        self.window = window
        self.name = f"MA({window}) Return"

    def fit(self, X, y, returns):
        return self

    def predict(self, X, returns):
        trailing = returns.rolling(self.window).mean()
        return trailing.reindex(X.index).fillna(0.0).to_numpy()
