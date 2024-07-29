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

    def __init__(self, name: str, estimator):
        self.name = name
        self.estimator = estimator
        self.model_ = None
        self.columns_: list[str] = []
