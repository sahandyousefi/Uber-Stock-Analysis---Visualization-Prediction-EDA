import numpy as np
import pandas as pd
import pytest

from uber_forecast.evaluation import walk_forward
from uber_forecast.features import build_features, make_supervised
from uber_forecast.models import MODEL_NAMES, build_models
from uber_forecast.models.baselines import HistoricalMean, MovingAverageReturn, RandomWalk
from uber_forecast.models.deep import make_windows
from uber_forecast.models.volatility import EWMAVolatility, GARCHModel, walk_forward_variance


@pytest.fixture
def supervised(frame, cfg):
    return make_supervised(frame, build_features(frame, cfg))


def test_registry_builds_every_model(cfg):
    models = build_models(cfg)
    assert list(models) == MODEL_NAMES
    with pytest.raises(KeyError):
        build_models(cfg, ["prophet"])


def test_baselines(frame):
    X = frame.iloc[-5:][["log_return"]]
    r = frame["log_return"]
    assert np.all(RandomWalk().fit(X, None, r).predict(X, r) == 0)
    hm = HistoricalMean().fit(X, None, r.iloc[:-5])
    assert np.isclose(hm.predict(X, r)[0], r.iloc[:-5].mean())
    ma = MovingAverageReturn(5).predict(X, r)
    assert np.isclose(ma[-1], r.iloc[-5:].mean())


def test_make_windows_shapes():
    w = make_windows(np.arange(20).reshape(10, 2), 3)
    assert w.shape == (8, 3, 2)
    assert np.array_equal(w[-1], np.arange(14, 20).reshape(3, 2))


@pytest.mark.parametrize("name", ["arima", "ets", "garch", "ridge", "xgboost", "lightgbm", "random_forest"])
def test_models_produce_finite_walk_forward(cfg, frame, supervised, name):
    cfg["models"]["arima"].update(max_p=1, max_q=1)
    cfg["models"]["random_forest"]["n_estimators"] = 50
    model = build_models(cfg, [name])[name]
    start = str(supervised.index[-40].date())
    preds = walk_forward(model, supervised, frame["log_return"], start, refit_every=20)
    assert len(preds) == 40
    assert np.isfinite(preds).all()
    assert preds.abs().max() < 0.2


def test_lstm_smoke(cfg, frame, supervised):
    cfg["models"]["lstm"].update(epochs=3, refit_every=20)
    model = build_models(cfg, ["lstm"])["lstm"]
    start = str(supervised.index[-20].date())
    preds = walk_forward(model, supervised, frame["log_return"], start)
    assert len(preds) == 20 and np.isfinite(preds).all()


def test_garch_variance_positive(frame):
    r = frame["log_return"]
    dates = r.index[-30:]
    var = walk_forward_variance([GARCHModel(), EWMAVolatility()], r, dates, refit_every=15)
    assert var.shape == (30, 2)
    assert (var > 0).all().all()


def test_garch_forecast_uses_past_only(frame):
    r = frame["log_return"]
    model = GARCHModel().fit(r.iloc[:-50])
    dates = r.index[-50:-40]
    a = model.forecast(r.iloc[:-40], dates)
    shocked = r.copy()
    shocked.iloc[-40:] *= 5
    b = model.forecast(shocked, dates)
    pd.testing.assert_frame_equal(a, b)
