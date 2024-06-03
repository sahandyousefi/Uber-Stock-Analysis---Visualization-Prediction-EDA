"""Common interface for next-day return forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Forecaster(ABC):
    """One-step-ahead forecaster of the next trading day's log return.

    ``fit`` receives the training features and targets plus the realised
    return series up to the forecast origin. ``predict`` receives feature rows
    for the forecast dates and the realised returns up to the last of those
    dates; the forecast for date t may only use information up to t.
    """

    name: str = "forecaster"
    refit_every: int | None = None

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, returns: pd.Series) -> Forecaster:
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame, returns: pd.Series) -> np.ndarray:
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
