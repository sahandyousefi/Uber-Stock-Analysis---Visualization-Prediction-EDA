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


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def directional_accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    return float(np.mean(np.sign(y_true[mask]) == np.sign(y_pred[mask])))


def out_of_sample_r2(y_true, y_pred, benchmark=0.0) -> float:
    y_true = np.asarray(y_true)
    bench = np.broadcast_to(np.asarray(benchmark, dtype=float), y_true.shape)
    return float(1.0 - np.sum((y_true - np.asarray(y_pred)) ** 2) / np.sum((y_true - bench) ** 2))
