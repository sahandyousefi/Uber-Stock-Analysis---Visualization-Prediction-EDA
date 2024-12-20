"""Classical time-series models: ARIMA on returns and damped Holt on log prices."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing

from .base import Forecaster


def _positional(series: pd.Series) -> pd.Series:
    """Drop the date index so statsmodels does not need a regular frequency."""
    return pd.Series(series.to_numpy(dtype=float))


def _one_step_from_filter(results, series: pd.Series, dates: pd.Index) -> pd.Series:
    """One-step forecasts made at each date in ``dates`` from fixed parameters.

    ``results.apply`` re-runs the Kalman filter on the extended sample without
    re-estimating. The fitted value at position s is the forecast of s made at
    s - 1, so the forecast made at date t is the fitted value one position later.
    The final date has no next observation, so it uses ``forecast(1)``.
    """
    applied = results.apply(_positional(series))
    fitted = pd.Series(np.asarray(applied.fittedvalues), index=series.index)
    ahead = fitted.shift(-1)
    ahead.iloc[-1] = float(np.asarray(applied.forecast(1))[0])
    return ahead.reindex(dates)


class ARIMAForecaster(Forecaster):
    """ARIMA(p, 0, q) with constant on daily log returns, order chosen by AIC."""

    name = "ARIMA"

    def __init__(self, max_p: int = 3, max_q: int = 3, order: tuple[int, int, int] | None = None):
        self.max_p = max_p
        self.max_q = max_q
        self.fixed_order = order
        self.order_: tuple[int, int, int] | None = None
        self.results_ = None

    def _fit_order(self, y: pd.Series, order):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ARIMA(y, order=order, trend="c").fit()

    def select_order(self, y: pd.Series) -> tuple[int, int, int]:
        best, best_aic = (0, 0, 0), np.inf
        for p, q in itertools.product(range(self.max_p + 1), range(self.max_q + 1)):
            try:
                aic = self._fit_order(y, (p, 0, q)).aic
            except (ValueError, np.linalg.LinAlgError):
                continue
            if aic < best_aic:
                best, best_aic = (p, 0, q), aic
        return best

    def fit(self, X, y, returns):
        r = _positional(returns.dropna())
        self.order_ = self.fixed_order or self.select_order(r)
        self.results_ = self._fit_order(r, self.order_)
        self.name = f"ARIMA{self.order_}"
        return self

    def predict(self, X, returns):
        r = returns.dropna()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _one_step_from_filter(self.results_, r, X.index).to_numpy()


class DampedHoltForecaster(Forecaster):
    """Exponential smoothing with damped additive trend on the log price.

    The log price is rebuilt from cumulative log returns, so the level is
    defined up to a constant that cancels in the forecast return.
    """

    name = "Damped Holt (ETS)"

    def __init__(self, damped_trend: bool = True):
        self.damped_trend = damped_trend
        self.results_ = None

    def fit(self, X, y, returns):
        log_price = _positional(returns.dropna().cumsum())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(log_price, trend=True, damped_trend=self.damped_trend)
            self.results_ = model.fit(disp=False)
        return self

    def predict(self, X, returns):
        log_price = returns.dropna().cumsum()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ahead = _one_step_from_filter(self.results_, log_price, X.index)
        return (ahead - log_price.reindex(X.index)).to_numpy()
