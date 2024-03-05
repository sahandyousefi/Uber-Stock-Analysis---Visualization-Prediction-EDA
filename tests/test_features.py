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


def test_rsi_extremes():
    up = pd.Series(np.arange(1.0, 40.0))
    assert np.isclose(rsi(up).iloc[-1], 100.0)
    down = pd.Series(np.arange(40.0, 1.0, -1.0))
    assert np.isclose(rsi(down).iloc[-1], 0.0)


def test_atr_is_positive(ohlcv):
    atr = average_true_range(ohlcv["High"], ohlcv["Low"], ohlcv["Close"]).dropna()
    assert (atr > 0).all()


def test_percent_b_at_mean_is_half():
    close = pd.Series(np.r_[np.tile([1.0, 2.0], 10), 1.5])
    assert np.isclose(bollinger_percent_b(close, window=21).iloc[-1], 0.5, atol=0.05)


def test_rolling_beta_recovers_true_beta():
    rng = np.random.default_rng(0)
    bench = pd.Series(rng.normal(0, 0.01, 500))
    asset = 1.7 * bench + pd.Series(rng.normal(0, 0.001, 500))
    assert np.isclose(rolling_beta(asset, bench, 100).iloc[-1], 1.7, atol=0.05)


def test_target_is_next_day_return(frame, cfg):
    data = make_supervised(frame, build_features(frame, cfg))
    t = data.index[10]
    nxt = frame.index[frame.index.get_loc(t) + 1]
    assert np.isclose(data.loc[t, TARGET], frame.loc[nxt, "log_return"])
    assert data.notna().all().all()


def test_features_do_not_look_ahead(frame, cfg):
    """Changing prices after date t must not change any feature on or before t."""
    base = build_features(frame, cfg)
    cut = frame.index[400]
    shocked = frame.copy()
    after = shocked.index > cut
    for col in ["open", "high", "low", "close", "bench_close"]:
        shocked.loc[after, col] *= 1.5
    shocked.loc[after, "volume"] *= 3
    shocked.loc[after, "log_return"] = np.log(shocked["close"]).diff()[after]
    shocked.loc[after, "bench_log_return"] = np.log(shocked["bench_close"]).diff()[after]
    changed = build_features(shocked, cfg)
    pd.testing.assert_frame_equal(base.loc[:cut], changed.loc[:cut])
