"""Conditional volatility models and their walk-forward evaluation."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from .base import Forecaster

SCALE = 100.0


class GARCHModel:
    """AR(1) mean with GJR-GARCH(p, o, q) variance and Student-t innovations.

    Returns are scaled to percent for numerical stability; forecasts are
    returned in decimal log-return units.
    """

    def __init__(self, p: int = 1, o: int = 1, q: int = 1, dist: str = "t", ar_lags: int = 1):
        self.p, self.o, self.q = p, o, q
        self.dist = dist
        self.ar_lags = ar_lags
        self.params_: pd.Series | None = None

    @property
    def label(self) -> str:
        kind = "GJR-GARCH" if self.o else "GARCH"
        return f"AR({self.ar_lags})-{kind}({self.p},{self.q})-{self.dist}"

    def _spec(self, returns: pd.Series):
        r = returns.dropna() * SCALE
        mean = "AR" if self.ar_lags else "Constant"
        return arch_model(
            r, mean=mean, lags=self.ar_lags or None, vol="GARCH",
            p=self.p, o=self.o, q=self.q, dist=self.dist, rescale=False,
        )

    def fit(self, returns: pd.Series) -> GARCHModel:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.params_ = self._spec(returns).fit(disp="off", show_warning=False).params
        return self

    def forecast(self, returns: pd.Series, dates: pd.Index) -> pd.DataFrame:
        """One-step mean and variance forecasts made at each date in ``dates``."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._spec(returns).fix(self.params_)
            fc = res.forecast(horizon=1, start=dates[0], reindex=False)
        out = pd.DataFrame(
            {"mean": fc.mean["h.1"] / SCALE, "variance": fc.variance["h.1"] / SCALE**2}
        )
        return out.reindex(dates)

    def summary_params(self) -> pd.Series:
        return self.params_.copy()


class GARCHForecaster(Forecaster):
    """Uses the conditional mean of the GARCH model as the return forecast."""

    def __init__(self, **kwargs):
        self.model = GARCHModel(**kwargs)
        self.name = self.model.label

    def fit(self, X, y, returns):
        self.model.fit(returns)
        return self

    def predict(self, X, returns):
        return self.model.forecast(returns, X.index)["mean"].to_numpy()


class EWMAVolatility:
    """RiskMetrics exponentially weighted variance."""

    def __init__(self, lam: float = 0.94):
        self.lam = lam
        self.label = f"EWMA ({lam})"

    def fit(self, returns: pd.Series) -> EWMAVolatility:
        return self

    def forecast(self, returns: pd.Series, dates: pd.Index) -> pd.DataFrame:
        r = returns.dropna()
        var = (r**2).ewm(alpha=1.0 - self.lam, adjust=False).mean()
        return pd.DataFrame({"variance": var.reindex(dates)})


class RollingVolatility:
    """Equal-weighted historical variance over a trailing window."""

    def __init__(self, window: int = 21):
        self.window = window
        self.label = f"Rolling {window}d"

    def fit(self, returns: pd.Series) -> RollingVolatility:
        return self

    def forecast(self, returns: pd.Series, dates: pd.Index) -> pd.DataFrame:
        var = returns.dropna().rolling(self.window).var()
        return pd.DataFrame({"variance": var.reindex(dates)})


def walk_forward_variance(models: list, returns: pd.Series, dates: pd.Index, refit_every: int = 21) -> pd.DataFrame:
    """Variance forecasts for the day after each date, refitting every block."""
    columns = {}
    for model in models:
        parts = []
        for i in range(0, len(dates), refit_every):
            block = dates[i : i + refit_every]
            model.fit(returns.loc[: block[0]])
            parts.append(model.forecast(returns.loc[: block[-1]], block)["variance"])
        columns[model.label] = pd.concat(parts)
    return pd.DataFrame(columns)


def annualised_vol(variance: pd.Series | np.ndarray, periods: int = 252):
    return np.sqrt(np.asarray(variance) * periods)
