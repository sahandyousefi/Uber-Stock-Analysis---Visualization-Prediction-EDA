from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Forecaster(ABC):

    name: str = "forecaster"
    refit_every: int | None = None

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, returns: pd.Series) -> Forecaster:
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame, returns: pd.Series) -> np.ndarray:
        ...
