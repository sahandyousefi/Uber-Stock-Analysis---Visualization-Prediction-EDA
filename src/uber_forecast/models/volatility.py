from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from .base import Forecaster

SCALE = 100.0


class GARCHModel:

    def __init__(self, p: int = 1, o: int = 1, q: int = 1, dist: str = "t", ar_lags: int = 1):
        self.p, self.o, self.q = p, o, q
        self.dist = dist
        self.ar_lags = ar_lags
        self.params_: pd.Series | None = None

    @property
    def label(self) -> str:
        kind = "GJR-GARCH" if self.o else "GARCH"
        return f"AR({self.ar_lags})-{kind}({self.p},{self.q})-{self.dist}"
