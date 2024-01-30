import numpy as np
import pandas as pd
import pytest

from uber_forecast.config import load_config


def _synthetic_ohlcv(n: int, seed: int, start_price: float = 40.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-05-10", periods=n, name="Date")
    ret = rng.normal(0.0004, 0.02, n)
    close = start_price * np.exp(np.cumsum(ret))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    vol = rng.integers(5_000_000, 40_000_000, n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def ohlcv():
    return _synthetic_ohlcv(600, seed=7)


@pytest.fixture
def frame(ohlcv):
    bench = _synthetic_ohlcv(len(ohlcv), seed=11, start_price=180.0)
    out = ohlcv.rename(columns=str.lower)
    out["bench_close"] = bench["Close"].to_numpy()
    out["log_return"] = np.log(out["close"]).diff()
    out["bench_log_return"] = np.log(out["bench_close"]).diff()
    return out.iloc[1:]
