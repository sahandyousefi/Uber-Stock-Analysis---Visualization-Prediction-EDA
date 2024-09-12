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


def test_backtest_costs_and_equity():
    idx = pd.bdate_range("2023-01-02", periods=4)
    realised = pd.Series(np.log([1.01, 0.99, 1.02, 1.0]), index=idx)
    pos = pd.Series([1.0, 1.0, 0.0, 1.0], index=idx)
    bt = run_backtest(pos, realised, cost_bps=10)
    assert bt["turnover"].tolist() == [1.0, 0.0, 1.0, 1.0]
    expected = np.array([0.01, -0.01, 0.0, 0.0]) - bt["turnover"].to_numpy() * 0.001
    assert np.allclose(bt["net"], expected)
    assert np.isclose(bt["equity"].iloc[-1], np.prod(1 + expected))


def test_performance_on_constant_returns():
    net = pd.Series([0.001] * 252)
    stats = performance(net, pd.Series(1.0, index=net.index))
    assert np.isclose(stats["total_return"], 1.001**252 - 1)
    assert stats["max_drawdown"] == 0
    assert stats["exposure"] == 1.0
