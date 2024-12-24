"""Walk-forward evaluation and forecast accuracy metrics."""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from scipy import stats

from .features import TARGET, feature_columns
from .models.base import Forecaster

log = logging.getLogger(__name__)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def directional_accuracy(y_true, y_pred) -> float:
    """Share of days where the forecast sign matches the realised sign."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if np.all(y_pred == 0):
        return float("nan")
    mask = y_true != 0
    return float(np.mean(np.sign(y_true[mask]) == np.sign(y_pred[mask])))


def out_of_sample_r2(y_true, y_pred, benchmark=0.0) -> float:
    """Campbell-Thompson R2 against a benchmark forecast (zero by default)."""
    y_true = np.asarray(y_true)
    bench = np.broadcast_to(np.asarray(benchmark, dtype=float), y_true.shape)
    return float(1.0 - np.sum((y_true - np.asarray(y_pred)) ** 2) / np.sum((y_true - bench) ** 2))


def diebold_mariano(e1, e2, h: int = 1, power: int = 2) -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold correction.

    A negative statistic means the first forecast has lower loss.
    """
    e1, e2 = np.asarray(e1, dtype=float), np.asarray(e2, dtype=float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    d_mean = d.mean()
    gamma = [np.sum((d[k:] - d_mean) * (d[: n - k] - d_mean)) / n for k in range(h)]
    var = (gamma[0] + 2.0 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan"), float("nan")
    dm = d_mean / np.sqrt(var)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * correction
    pvalue = 2.0 * stats.t.sf(np.abs(stat), df=n - 1)
    return float(stat), float(pvalue)


def walk_forward(
    model: Forecaster,
    data: pd.DataFrame,
    returns: pd.Series,
    test_start: str,
    refit_every: int = 21,
) -> pd.Series:
    """Expanding-window walk-forward forecasts of the next-day log return.

    The model is refit at the start of every block of ``refit_every`` test days
    using only rows whose target was already observed, then asked for one-step
    forecasts for each day of the block.
    """
    cols = feature_columns(data)
    test_index = data.index[data.index >= pd.Timestamp(test_start)]
    step = model.refit_every or refit_every
    preds = []
    started = time.perf_counter()
    for i in range(0, len(test_index), step):
        block = test_index[i : i + step]
        origin = block[0]
        train = data.loc[data.index < origin]
        model.fit(train[cols], train[TARGET], returns.loc[:origin])
        block_pred = model.predict(data.loc[block, cols], returns.loc[: block[-1]])
        preds.append(pd.Series(np.asarray(block_pred, dtype=float), index=block))
    log.info("%s finished in %.1fs", model.name, time.perf_counter() - started)
    return pd.concat(preds).rename(model.name)


def forecast_metrics(actual: pd.Series, forecasts: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """Return-level and price-level accuracy for every forecast column."""
    rows = []
    base_close = close.reindex(actual.index)
    next_close = base_close * np.exp(actual)
    for name in forecasts.columns:
        pred = forecasts[name].reindex(actual.index)
        price_pred = base_close * np.exp(pred)
        rows.append(
            {
                "model": name,
                "rmse_ret": rmse(actual, pred),
                "mae_ret": mae(actual, pred),
                "oos_r2": out_of_sample_r2(actual, pred),
                "dir_acc": directional_accuracy(actual, pred),
                "rmse_price": rmse(next_close, price_pred),
                "mape_price": mape(next_close, price_pred),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def dm_table(actual: pd.Series, forecasts: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Diebold-Mariano tests of every model against a reference forecast."""
    ref_err = actual - forecasts[reference]
    rows = []
    for name in forecasts.columns:
        if name == reference:
            continue
        stat, p = diebold_mariano(actual - forecasts[name], ref_err)
        rows.append({"model": name, "dm_stat": stat, "p_value": p})
    return pd.DataFrame(rows).set_index("model")


def qlike(realised_var, forecast_var) -> float:
    """QLIKE loss, robust to noise in the volatility proxy."""
    rv, fv = np.asarray(realised_var), np.asarray(forecast_var)
    ratio = rv / fv
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def volatility_metrics(realised_var: pd.Series, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of variance forecasts against squared returns."""
    rows = []
    proxy = realised_var.clip(lower=1e-10)
    for name in forecasts.columns:
        fv = forecasts[name].reindex(proxy.index)
        rows.append(
            {
                "model": name,
                "rmse_vol": rmse(np.sqrt(proxy), np.sqrt(fv)),
                "mse_var": float(np.mean((proxy - fv) ** 2)),
                "qlike": qlike(proxy, fv),
            }
        )
    return pd.DataFrame(rows).set_index("model")
