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


def test_directional_accuracy_undefined_for_zero_forecast():
    assert np.isnan(directional_accuracy([0.1, -0.2], [0.0, 0.0]))


def test_oos_r2_zero_for_benchmark():
    y = np.array([0.01, -0.02, 0.03])
    assert out_of_sample_r2(y, np.zeros(3)) == 0.0


def test_diebold_mariano_sign_and_symmetry():
    rng = np.random.default_rng(1)
    good, bad = rng.normal(0, 1, 300), rng.normal(0, 2, 300)
    stat, p = diebold_mariano(good, bad)
    stat_rev, p_rev = diebold_mariano(bad, good)
    assert stat < 0 and p < 0.01
    assert np.isclose(stat, -stat_rev) and np.isclose(p, p_rev)


def test_qlike_minimised_at_truth():
    rv = np.array([1.0, 2.0, 3.0])
    assert qlike(rv, rv) == pytest.approx(0.0)
    assert qlike(rv, rv * 1.3) > 0


class _Recorder(Forecaster):
    name = "recorder"

    def __init__(self):
        self.calls = []

    def fit(self, X, y, returns):
        self.last_train = X.index.max()
        self.last_return = returns.index.max()
        return self

    def predict(self, X, returns):
        self.calls.append((self.last_train, self.last_return, X.index.min(), X.index.max(), returns.index.max()))
        return np.zeros(len(X))


def test_walk_forward_has_no_leakage(frame):
    data = pd.DataFrame({"x": frame["log_return"], TARGET: frame["log_return"].shift(-1)}).dropna()
    model = _Recorder()
    preds = walk_forward(model, data, frame["log_return"], str(data.index[300].date()), refit_every=20)
    assert preds.index.equals(data.index[300:])
    for last_train, last_return, first, last, ret_end in model.calls:
        assert last_train < first
        assert last_return == first
        assert ret_end == last
