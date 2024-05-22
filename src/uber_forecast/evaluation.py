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


def diebold_mariano(e1, e2, h: int = 1, power: int = 2) -> tuple[float, float]:
    e1, e2 = np.asarray(e1, dtype=float), np.asarray(e2, dtype=float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    d_mean = d.mean()
    gamma = [np.sum((d[k:] - d_mean) * (d[: n - k] - d_mean)) / n for k in range(h)]
    var = (gamma[0] + 2.0 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan"), float("nan")
    dm = d_mean / np.sqrt(var)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * correction
    pvalue = 2.0 * stats.t.sf(np.abs(stat), df=n - 1)
    return float(stat), float(pvalue)
