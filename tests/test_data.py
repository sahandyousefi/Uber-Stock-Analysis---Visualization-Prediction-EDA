import numpy as np
import pandas as pd
import pytest

from uber_forecast.data import load_dataset, load_prices, log_returns, split_by_date, validate_prices


def test_validate_accepts_clean_data(ohlcv):
    validate_prices(ohlcv)
