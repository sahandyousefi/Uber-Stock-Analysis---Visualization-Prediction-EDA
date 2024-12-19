"""Supervised learning models on engineered features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .base import Forecaster


class SklearnForecaster(Forecaster):
    """Adapter for any scikit-learn compatible regressor."""

    def __init__(self, name: str, estimator):
        self.name = name
        self.estimator = estimator
        self.model_ = None
        self.columns_: list[str] = []

    def fit(self, X, y, returns):
        self.columns_ = list(X.columns)
        self.model_ = clone(self.estimator).fit(X.to_numpy(), y.to_numpy())
        return self

    def predict(self, X, returns):
        return self.model_.predict(X[self.columns_].to_numpy())

    def feature_importance(self) -> pd.Series:
        est = self.model_[-1] if isinstance(self.model_, Pipeline) else self.model_
        if hasattr(est, "feature_importances_"):
            values = est.feature_importances_
        elif hasattr(est, "coef_"):
            values = np.abs(est.coef_)
        else:
            raise AttributeError(f"{self.name} exposes no importances")
        imp = pd.Series(values, index=self.columns_, dtype=float)
        return (imp / imp.sum()).sort_values(ascending=False)


def ridge(alpha: float = 50.0, seed: int = 42) -> SklearnForecaster:
    return SklearnForecaster("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=alpha)))


def random_forest(seed: int = 42, **params) -> SklearnForecaster:
    est = RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    return SklearnForecaster("Random Forest", est)


def xgboost(seed: int = 42, **params) -> SklearnForecaster:
    est = XGBRegressor(objective="reg:squarederror", random_state=seed, n_jobs=2, verbosity=0, **params)
    return SklearnForecaster("XGBoost", est)


def lightgbm(seed: int = 42, **params) -> SklearnForecaster:
    est = LGBMRegressor(random_state=seed, n_jobs=2, verbose=-1, importance_type="gain", **params)
    return SklearnForecaster("LightGBM", est)


SEARCH_SPACES = {
    "ridge": {"alpha": [10.0, 100.0, 1000.0, 10000.0]},
    "xgboost": {
        "max_depth": [2, 3],
        "learning_rate": [0.01, 0.03],
        "n_estimators": [200, 400],
        "reg_lambda": [1.0, 10.0],
    },
    "lightgbm": {
        "num_leaves": [4, 7, 15],
        "learning_rate": [0.01, 0.03],
        "n_estimators": [200, 400],
        "min_child_samples": [20, 60],
    },
}


def tune_time_series(
    factory, base_params: dict, grid: dict, X: pd.DataFrame, y: pd.Series, n_splits: int = 4, seed: int = 42
) -> tuple[dict, pd.DataFrame]:
    """Grid search scored by mean squared error over expanding time-series folds."""
    splitter = TimeSeriesSplit(n_splits=n_splits)
    records = []
    for candidate in ParameterGrid(grid):
        params = {**base_params, **candidate}
        losses = []
        for train_idx, val_idx in splitter.split(X):
            model = factory(seed=seed, **params).fit(X.iloc[train_idx], y.iloc[train_idx], None)
            pred = model.predict(X.iloc[val_idx], None)
            losses.append(float(np.mean((y.iloc[val_idx].to_numpy() - pred) ** 2)))
        records.append({**candidate, "cv_mse": float(np.mean(losses)), "cv_mse_std": float(np.std(losses))})
    table = pd.DataFrame(records).sort_values("cv_mse").reset_index(drop=True)
    best = {k: next(v for v in grid[k] if v == table.loc[0, k]) for k in grid}
    return {**base_params, **best}, table
