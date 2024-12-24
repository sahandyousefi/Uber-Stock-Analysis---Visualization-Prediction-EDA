"""End-to-end analysis: diagnostics, walk-forward forecasting, volatility and backtest."""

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
from .models.ml import SEARCH_SPACES, lightgbm, ridge, tune_time_series, xgboost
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


def run_diagnostics(cfg: dict, art: Artifacts) -> dict[str, pd.DataFrame]:
    fig_dir, res_dir = _dirs(cfg)
    frame = art.frame
    log_price = np.log(frame["close"])
    tables = {
        "stationarity": diag.stationarity_table(
            {"log_price": log_price, "log_return": frame["log_return"], "abs_return": frame["log_return"].abs()}
        ),
        "return_summary": diag.return_summary(frame["log_return"]).to_frame("UBER").join(
            diag.return_summary(frame["bench_log_return"]).to_frame("QQQ")
        ),
        "residual_diagnostics": diag.residual_diagnostics(frame["log_return"]),
    }
    for name, table in tables.items():
        table.to_csv(res_dir / f"{name}.csv", float_format="%.6g")

    plotting.set_style()
    plotting.price_overview(frame, fig_dir / "price_overview.png")
    plotting.return_distribution(frame["log_return"], fig_dir / "return_distribution.png")
    plotting.rolling_risk(frame, fig_dir / "rolling_volatility_drawdown.png")
    plotting.acf_pacf(frame["log_return"], fig_dir / "acf_pacf.png")
    plotting.stl_plot(diag.stl_decompose(log_price), fig_dir / "stl_decomposition.png")
    return tables


def tune(cfg: dict, art: Artifacts) -> dict:
    """Tune boosting models on data strictly before the test period."""
    _, res_dir = _dirs(cfg)
    if not cfg["tuning"]["enabled"]:
        return {}
    pre = art.data.loc[art.data.index < pd.Timestamp(cfg["split"]["test_start"])]
    X, y = pre[feature_columns(pre)], pre[TARGET]
    factories = {"ridge": ridge, "xgboost": xgboost, "lightgbm": lightgbm}
    tuned = {}
    for name in cfg["tuning"]["models"]:
        params, table = tune_time_series(
            factories[name], cfg["models"][name], SEARCH_SPACES[name], X, y,
            n_splits=cfg["tuning"]["n_splits"], seed=cfg["seed"],
        )
        tuned[name] = params
        table.to_csv(res_dir / f"tuning_{name}.csv", index=False, float_format="%.6g")
        log.info("tuned %s: %s", name, params)
    with open(res_dir / "tuned_params.json", "w", encoding="utf-8") as handle:
        json.dump(tuned, handle, indent=2)
    return tuned


def run_forecasts(cfg: dict, art: Artifacts, names: list[str] | None = None, tuned: dict | None = None) -> Artifacts:
    fig_dir, res_dir = _dirs(cfg)
    returns = art.frame["log_return"]
    models = build_models(cfg, names, tuned)
    preds = {}
    for key, model in models.items():
        log.info("walk-forward: %s", key)
        preds[model.name] = walk_forward(
            model, art.data, returns, cfg["split"]["test_start"], cfg["walk_forward"]["refit_every"]
        )
        art.extras[key] = model

    forecasts = pd.DataFrame(preds)
    ml_cols = [m.name for k, m in models.items() if k in {"ridge", "lightgbm", "xgboost", "lstm"}]
    if len(ml_cols) >= 2:
        forecasts["Ensemble (ML mean)"] = forecasts[ml_cols].mean(axis=1)

    actual = art.data.loc[forecasts.index, TARGET]
    metrics = forecast_metrics(actual, forecasts, art.frame["close"]).sort_values("rmse_ret")
    reference = "Random Walk" if "Random Walk" in forecasts else forecasts.columns[0]
    dm = dm_table(actual, forecasts, reference)
    metrics = metrics.join(dm, how="left")

    forecasts.assign(actual=actual).to_csv(res_dir / "forecasts.csv", float_format="%.6g")
    metrics.to_csv(res_dir / "forecast_metrics.csv", float_format="%.6g")

    plotting.set_style()
    plotting.metric_bars(metrics, fig_dir / "model_rmse.png", reference=reference)
    best_challenger = metrics.drop(index=reference).index[0]
    show = [c for c in dict.fromkeys([reference, best_challenger, "LSTM"]) if c in forecasts]
    window = slice("2023-09-01", None)
    plotting.forecast_vs_actual(
        art.frame["close"], actual.loc[window], forecasts.loc[window, show], fig_dir / "forecast_vs_actual.png"
    )
    if "lightgbm" in models:
        imp = models["lightgbm"].feature_importance()
        imp.to_csv(res_dir / "lightgbm_feature_importance.csv", header=["importance"], float_format="%.6g")
        plotting.feature_importance(imp, fig_dir / "feature_importance.png")
    if "lstm" in models:
        plotting.lstm_learning_curve(models["lstm"].history_, fig_dir / "lstm_learning_curve.png")

    art.forecasts, art.metrics = forecasts, metrics
    return art


def run_volatility(cfg: dict, art: Artifacts) -> Artifacts:
    fig_dir, res_dir = _dirs(cfg)
    returns = art.frame["log_return"]
    dates = art.data.index[art.data.index >= pd.Timestamp(cfg["split"]["test_start"])]
    g = cfg["models"]["garch"]
    garch = GARCHModel(p=g["p"], q=g["q"], dist=g["dist"])
    models = [garch, EWMAVolatility(0.94), RollingVolatility(21)]
    variance = walk_forward_variance(models, returns, dates, cfg["walk_forward"]["refit_every"])
    realised = art.data.loc[dates, TARGET] ** 2
    vm = volatility_metrics(realised, variance).sort_values("qlike")
    vm.to_csv(res_dir / "volatility_metrics.csv", float_format="%.6g")
    garch.fit(returns.loc[: dates[0]]).summary_params().to_csv(res_dir / "garch_params.csv", header=["estimate"], float_format="%.6g")

    plotting.set_style()
    shifted = art.data.loc[dates, TARGET].abs()
    plotting.volatility_forecasts(shifted, variance, fig_dir / "volatility_forecasts.png")
    art.variance = variance
    art.extras["volatility_metrics"] = vm
    return art


def run_backtest(cfg: dict, art: Artifacts, strategies: list[str] | None = None) -> pd.DataFrame:
    fig_dir, res_dir = _dirs(cfg)
    b = cfg["backtest"]
    realised = art.data.loc[art.forecasts.index, TARGET]
    cols = strategies or [c for c in art.forecasts.columns if c != "Random Walk"]
    garch_var = art.variance.iloc[:, 0] if not art.variance.empty else None

    plain, curves = compare_strategies(art.forecasts[cols], realised, b["cost_bps"], b["threshold"])
    plain.to_csv(res_dir / "backtest_long_flat.csv", float_format="%.6g")
    if garch_var is not None:
        scaled, _ = compare_strategies(
            art.forecasts[cols], realised, b["cost_bps"], b["threshold"], garch_var, b["vol_target"]
        )
        scaled.to_csv(res_dir / "backtest_vol_targeted.csv", float_format="%.6g")

    plotting.set_style()
    top = plain.drop(index="Buy & Hold").sort_values("sharpe", ascending=False).index[:4].tolist()
    plotting.equity_curves(curves[["Buy & Hold", *top]], fig_dir / "equity_curves.png")
    return plain


def run_all(cfg: dict, names: list[str] | None = None) -> Artifacts:
    art = prepare(cfg)
    run_diagnostics(cfg, art)
    tuned = tune(cfg, art)
    run_forecasts(cfg, art, names, tuned)
    run_volatility(cfg, art)
    run_backtest(cfg, art)
    return art
