import numpy as np
import pandas as pd
import pytest

from uber_forecast.data import load_dataset, load_prices, log_returns, split_by_date, validate_prices


def test_validate_accepts_clean_data(ohlcv):
    validate_prices(ohlcv)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.drop(columns="Volume"), "missing columns"),
        (lambda d: d.assign(Close=np.where(np.arange(len(d)) == 3, np.nan, d["Close"])), "missing values"),
        (lambda d: d.assign(Low=-d["Low"]), "strictly positive"),
        (lambda d: d.assign(High=d["Low"] * 0.5), "OHLC consistency"),
        (lambda d: d.iloc[::-1], "sorted"),
    ],
)
def test_validate_rejects_bad_data(ohlcv, mutate, message):
    with pytest.raises(ValueError, match=message):
        validate_prices(mutate(ohlcv))


def test_load_prices_roundtrip(tmp_path, ohlcv):
    path = tmp_path / "prices.csv"
    ohlcv.to_csv(path)
    loaded = load_prices(path)
    assert loaded.index.equals(ohlcv.index)
    assert np.allclose(loaded["Close"], ohlcv["Close"])


def test_log_returns_include_dividends():
    close = pd.Series([100.0, 100.0, 101.0])
    divs = pd.Series([0.0, 1.0, 0.0])
    r = log_returns(close, divs)
    assert np.isclose(r.iloc[1], np.log(1.01))
    assert np.isclose(r.iloc[2], np.log(1.01))


def test_split_by_date(frame):
    train, test = split_by_date(frame, "2020-06-01")
    assert train.index.max() < pd.Timestamp("2020-06-01") <= test.index.min()
    assert len(train) + len(test) == len(frame)


def test_bundled_dataset_is_aligned(cfg):
    data = load_dataset(cfg)
    assert data.index.is_monotonic_increasing
    assert data[["close", "bench_close", "log_return", "bench_log_return"]].notna().all().all()
    assert data.index.min() > pd.Timestamp(cfg["data"]["start"])
    assert data.index.max() <= pd.Timestamp(cfg["data"]["end"])
