"""Figures used in the report and the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

PALETTE = ["#1f3b73", "#d1495b", "#00798c", "#edae49", "#66a182", "#8d6a9f", "#2e4057", "#a5a5a5"]


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
            "font.size": 10,
        }
    )


def save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return path


def price_overview(frame: pd.DataFrame, path) -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    close = frame["close"]
    ax1.plot(close.index, close, lw=1.2, label="Close")
    for w, color in [(50, PALETTE[2]), (200, PALETTE[1])]:
        ax1.plot(close.index, close.rolling(w).mean(), lw=1.0, color=color, label=f"SMA {w}")
    ax1.set_title("UBER daily close with 50 and 200 day moving averages")
    ax1.set_ylabel("USD")
    ax1.legend(loc="upper left", frameon=False)
    ax2.bar(frame.index, frame["volume"] / 1e6, width=1.0, color=PALETTE[7])
    ax2.set_ylabel("Volume (M)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return save(fig, path)


def return_distribution(returns: pd.Series, path) -> Path:
    r = returns.dropna()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.hist(r, bins=80, density=True, alpha=0.75, color=PALETTE[0], label="Empirical")
    grid = np.linspace(r.min(), r.max(), 400)
    ax1.plot(grid, stats.norm.pdf(grid, r.mean(), r.std()), color=PALETTE[1], lw=1.5, label="Normal fit")
    df, loc, scale = stats.t.fit(r)
    ax1.plot(grid, stats.t.pdf(grid, df, loc, scale), color=PALETTE[3], lw=1.5, label=f"Student-t fit (df={df:.1f})")
    ax1.set_title("Distribution of daily log returns")
    ax1.legend(frameon=False)
    stats.probplot(r, dist="norm", plot=ax2)
    ax2.get_lines()[0].set(markersize=3, color=PALETTE[0])
    ax2.get_lines()[1].set(color=PALETTE[1])
    ax2.set_title("Normal Q-Q plot")
    return save(fig, path)


def rolling_risk(frame: pd.DataFrame, path) -> Path:
    r = frame["log_return"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for w in (21, 63):
        ax1.plot(r.index, r.rolling(w).std() * np.sqrt(252), lw=1.1, label=f"{w}-day")
    ax1.set_title("Annualised rolling volatility")
    ax1.legend(frameon=False)
    dd = frame["close"] / frame["close"].cummax() - 1.0
    ax2.fill_between(dd.index, dd, 0, color=PALETTE[1], alpha=0.35)
    ax2.set_title("Drawdown from running peak")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    return save(fig, path)


def acf_pacf(returns: pd.Series, path, lags: int = 30) -> Path:
    r = returns.dropna()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    plot_acf(r, lags=lags, ax=axes[0, 0], zero=False, title="ACF of returns")
    plot_pacf(r, lags=lags, ax=axes[0, 1], zero=False, method="ywm", title="PACF of returns")
    plot_acf(r**2, lags=lags, ax=axes[1, 0], zero=False, title="ACF of squared returns")
    plot_acf(r.abs(), lags=lags, ax=axes[1, 1], zero=False, title="ACF of absolute returns")
    fig.tight_layout()
    return save(fig, path)


def stl_plot(decomp: pd.DataFrame, path) -> Path:
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    for ax, col in zip(axes, ["observed", "trend", "seasonal", "resid"], strict=True):
        ax.plot(decomp.index, decomp[col], lw=0.9, color=PALETTE[0] if col != "resid" else PALETTE[7])
        ax.set_ylabel(col.capitalize())
    axes[0].set_title("STL decomposition of log price (period = 21 trading days)")
    return save(fig, path)


def forecast_vs_actual(close: pd.Series, actual: pd.Series, forecasts: pd.DataFrame, path) -> Path:
    base = close.reindex(actual.index)
    realised_price = base * np.exp(actual)
    target_dates = close.index[close.index.get_indexer(actual.index) + 1]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(target_dates, realised_price.to_numpy(), color="black", lw=1.4, label="Actual close")
    for name in forecasts.columns:
        ax.plot(target_dates, (base * np.exp(forecasts[name])).to_numpy(), lw=1.0, alpha=0.85, label=name)
    ax.set_title("One-day-ahead price forecasts on the 2023 test period")
    ax.set_ylabel("USD")
    ax.legend(frameon=False, ncol=3)
    return save(fig, path)


def metric_bars(metrics: pd.DataFrame, path, column: str = "rmse_ret", reference: str = "Random Walk") -> Path:
    data = metrics[column].sort_values()
    colors = [PALETTE[1] if name == reference else PALETTE[0] for name in data.index]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(data.index, data.to_numpy() * 100, color=colors)
    ax.axvline(metrics.loc[reference, column] * 100, color=PALETTE[1], ls="--", lw=1)
    ax.set_xlabel("RMSE of next-day log return (%)")
    ax.set_title("Out-of-sample error by model (lower is better)")
    lo = data.min() * 100
    ax.set_xlim(lo * 0.98, data.max() * 100 * 1.01)
    ax.invert_yaxis()
    return save(fig, path)


def feature_importance(importance: pd.Series, path, top: int = 15) -> Path:
    imp = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.to_numpy(), color=PALETTE[2])
    ax.set_title("LightGBM feature importance (share of total gain)")
    return save(fig, path)


def volatility_forecasts(realised_abs: pd.Series, forecasts: pd.DataFrame, path) -> Path:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(realised_abs.index, realised_abs * np.sqrt(252), color=PALETTE[7], lw=0.8, label="|return| (annualised)")
    for name in forecasts.columns:
        ax.plot(forecasts.index, np.sqrt(forecasts[name] * 252), lw=1.3, label=name)
    ax.set_title("One-day-ahead volatility forecasts, 2023")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(frameon=False, ncol=4)
    return save(fig, path)


def equity_curves(curves: pd.DataFrame, path) -> Path:
    fig, ax = plt.subplots(figsize=(12, 5))
    for name in curves.columns:
        lw, color = (2.0, "black") if name == "Buy & Hold" else (1.1, None)
        ax.plot(curves.index, curves[name], lw=lw, color=color, label=name)
    ax.set_title("Growth of $1, long/flat strategies after 5 bps costs (2023)")
    ax.legend(frameon=False, ncol=3)
    return save(fig, path)


def lstm_learning_curve(history: list[float], path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(history) + 1), history, marker="o", ms=3)
    best = int(np.argmin(history))
    ax.axvline(best + 1, color=PALETTE[1], ls="--", lw=1, label=f"best epoch {best + 1}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Huber loss")
    ax.set_title("LSTM early stopping")
    ax.legend(frameon=False)
    return save(fig, path)
