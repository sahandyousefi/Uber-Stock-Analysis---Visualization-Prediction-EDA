import numpy as np
import pandas as pd
import pytest

from uber_forecast.evaluation import (
    diebold_mariano,
    directional_accuracy,
    mape,
    out_of_sample_r2,
    qlike,
    rmse,
    walk_forward,
)
from uber_forecast.features import TARGET
from uber_forecast.models.base import Forecaster


def test_basic_metrics():
    y, p = np.array([1.0, -1.0, 2.0]), np.array([1.0, 1.0, 2.0])
    assert np.isclose(rmse(y, p), np.sqrt(4 / 3))
    assert np.isclose(directional_accuracy(y, p), 2 / 3)
    assert np.isclose(mape([100.0, 200.0], [110.0, 180.0]), 10.0)
