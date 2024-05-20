from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from scipy import stats

from .features import TARGET, feature_columns
from .models.base import Forecaster

log = logging.getLogger(__name__)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))
