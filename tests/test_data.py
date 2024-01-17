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
