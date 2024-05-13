from __future__ import annotations

import numpy as np

from .base import Forecaster


class RandomWalk(Forecaster):

    name = "Random Walk"

    def fit(self, X, y, returns):
        return self
