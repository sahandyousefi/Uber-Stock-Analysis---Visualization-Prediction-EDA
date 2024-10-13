"""Model registry."""

from __future__ import annotations

from .base import Forecaster
from .baselines import HistoricalMean, MovingAverageReturn, RandomWalk


def build_models(cfg: dict, names: list[str] | None = None, tuned: dict | None = None) -> dict[str, Forecaster]:
    """Instantiate the forecasters named in ``names`` (all when omitted)."""
    from .deep import LSTMForecaster
    from .ml import lightgbm, random_forest, ridge, xgboost
    from .statistical import ARIMAForecaster, DampedHoltForecaster
    from .volatility import GARCHForecaster

    m = cfg["models"]
    seed = cfg["seed"]
    tuned = tuned or {}
    garch = m["garch"]
    factories = {
        "random_walk": lambda: RandomWalk(),
        "historical_mean": lambda: HistoricalMean(),
        "ma_return": lambda: MovingAverageReturn(21),
        "arima": lambda: ARIMAForecaster(**m["arima"]),
        "ets": lambda: DampedHoltForecaster(**m["ets"]),
        "garch": lambda: GARCHForecaster(p=garch["p"], q=garch["q"], dist=garch["dist"]),
        "ridge": lambda: ridge(seed=seed, **tuned.get("ridge", m["ridge"])),
        "random_forest": lambda: random_forest(seed=seed, **m["random_forest"]),
        "xgboost": lambda: xgboost(seed=seed, **tuned.get("xgboost", m["xgboost"])),
        "lightgbm": lambda: lightgbm(seed=seed, **tuned.get("lightgbm", m["lightgbm"])),
        "lstm": lambda: LSTMForecaster(seed=seed, **m["lstm"]),
    }
    names = names or list(factories)
    unknown = sorted(set(names) - set(factories))
    if unknown:
        raise KeyError(f"unknown models: {unknown}")
    return {name: factories[name]() for name in names}


MODEL_NAMES = [
    "random_walk", "historical_mean", "ma_return", "arima", "ets", "garch",
    "ridge", "random_forest", "xgboost", "lightgbm", "lstm",
]

__all__ = ["Forecaster", "build_models", "MODEL_NAMES"]
