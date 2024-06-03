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


def _one_step_from_filter(results, series: pd.Series, dates: pd.Index) -> pd.Series:
    applied = results.apply(_positional(series))
    fitted = pd.Series(np.asarray(applied.fittedvalues), index=series.index)
    ahead = fitted.shift(-1)
    ahead.iloc[-1] = float(np.asarray(applied.forecast(1))[0])
    return ahead.reindex(dates)
