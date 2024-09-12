import numpy as np
import pandas as pd

from uber_forecast.backtest import performance, run_backtest, signal_positions


def test_signal_positions_long_flat():
    f = pd.Series([0.01, -0.02, 0.0, 0.005])
    assert signal_positions(f).tolist() == [1.0, 0.0, 0.0, 1.0]
    assert signal_positions(f, allow_short=True).tolist() == [1.0, -1.0, 0.0, 1.0]


def test_vol_targeting_never_levers():
    f = pd.Series([0.01, 0.01])
    var = pd.Series([1e-6, 0.01])
    pos = signal_positions(f, variance=var, vol_target=0.2)
    assert pos.iloc[0] == 1.0 and 0 < pos.iloc[1] < 1.0
