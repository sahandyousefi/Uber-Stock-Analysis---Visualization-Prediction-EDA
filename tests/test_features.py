import numpy as np
import pandas as pd

from uber_forecast.features import (
    TARGET,
    average_true_range,
    bollinger_percent_b,
    build_features,
    make_supervised,
    rolling_beta,
    rsi,
)


def test_rsi_bounds(ohlcv):
    values = rsi(ohlcv["Close"]).dropna()
    assert values.between(0, 100).all()
