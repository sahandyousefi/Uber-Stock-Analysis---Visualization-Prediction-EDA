from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing

from .base import Forecaster


def _positional(series: pd.Series) -> pd.Series:
    return pd.Series(series.to_numpy(dtype=float))
