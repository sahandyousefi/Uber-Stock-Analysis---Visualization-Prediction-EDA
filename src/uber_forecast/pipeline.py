from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import diagnostics as diag
from . import plotting
from .backtest import compare_strategies
from .config import resolve
from .data import load_dataset
from .evaluation import dm_table, forecast_metrics, volatility_metrics, walk_forward
from .features import TARGET, build_features, feature_columns, make_supervised
from .models import build_models
from .models.ml import SEARCH_SPACES, lightgbm, tune_time_series, xgboost
from .models.volatility import EWMAVolatility, GARCHModel, RollingVolatility, walk_forward_variance

log = logging.getLogger(__name__)


@dataclass
class Artifacts:
    frame: pd.DataFrame
    data: pd.DataFrame
    forecasts: pd.DataFrame = field(default_factory=pd.DataFrame)
    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    variance: pd.DataFrame = field(default_factory=pd.DataFrame)
    extras: dict = field(default_factory=dict)


def _dirs(cfg: dict):
    fig_dir, res_dir = resolve(cfg["output"]["figures"]), resolve(cfg["output"]["results"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir, res_dir


def prepare(cfg: dict) -> Artifacts:
    frame = load_dataset(cfg)
    data = make_supervised(frame, build_features(frame, cfg))
    log.info("dataset: %d rows, %d features, %s to %s", len(data), len(feature_columns(data)), data.index[0].date(), data.index[-1].date())
    return Artifacts(frame=frame, data=data)
