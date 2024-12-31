"""Vectorised backtest that turns return forecasts into daily positions."""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = 252


def signal_positions(
    forecast: pd.Series,
    threshold: float = 0.0,
    allow_short: bool = False,
    variance: pd.Series | None = None,
    vol_target: float | None = None,
) -> pd.Series:
    """Map forecasts to positions held over the next trading day.

    Long when the forecast exceeds ``threshold``; short below ``-threshold`` if
    shorting is allowed; flat otherwise. With a variance forecast and an annual
    ``vol_target`` the position is scaled down, never levered above one.
    """
    pos = (forecast > threshold).astype(float)
    if allow_short:
        pos = pos - (forecast < -threshold).astype(float)
    if variance is not None and vol_target is not None:
        daily_target = vol_target / np.sqrt(PERIODS)
        scale = (daily_target / np.sqrt(variance.reindex(forecast.index))).clip(upper=1.0)
        pos = pos * scale.fillna(1.0)
    return pos.rename("position")


def run_backtest(positions: pd.Series, realised: pd.Series, cost_bps: float = 5.0) -> pd.DataFrame:
    """Daily strategy returns; ``realised`` is the log return earned by the position."""
    pos = positions.reindex(realised.index).fillna(0.0)
    simple = np.expm1(realised)
    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0])
    gross = pos * simple
    net = gross - turnover * cost_bps / 1e4
    return pd.DataFrame(
        {"position": pos, "asset_return": simple, "gross": gross, "net": net,
         "turnover": turnover, "equity": (1.0 + net).cumprod()}
    )


def performance(net: pd.Series, positions: pd.Series | None = None) -> dict:
    """Standard performance statistics for a daily simple-return series."""
    equity = (1.0 + net).cumprod()
    years = len(net) / PERIODS
    total = equity.iloc[-1] - 1.0
    cagr = equity.iloc[-1] ** (1.0 / years) - 1.0 if years > 0 else np.nan
    vol = net.std() * np.sqrt(PERIODS)
    downside = net[net < 0].std() * np.sqrt(PERIODS)
    max_dd = (equity / equity.cummax() - 1.0).min()
    stats = {
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": net.mean() / net.std() * np.sqrt(PERIODS) if net.std() > 0 else np.nan,
        "sortino": net.mean() * PERIODS / downside if downside > 0 else np.nan,
        "max_drawdown": max_dd,
        "calmar": cagr / abs(max_dd) if max_dd < 0 else np.nan,
    }
    if positions is not None:
        active = positions != 0
        stats["exposure"] = float(active.mean())
        stats["hit_rate"] = float((net[active] > 0).mean()) if active.any() else np.nan
        stats["turnover"] = float(positions.diff().abs().sum() / years)
    return stats


def compare_strategies(
    forecasts: pd.DataFrame,
    realised: pd.Series,
    cost_bps: float = 5.0,
    threshold: float = 0.0,
    variance: pd.Series | None = None,
    vol_target: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest every forecast column next to buy-and-hold."""
    curves, rows = {}, []
    bh = run_backtest(pd.Series(1.0, index=realised.index), realised, cost_bps)
    curves["Buy & Hold"] = bh["equity"]
    rows.append({"strategy": "Buy & Hold", **performance(bh["net"], bh["position"])})
    for name in forecasts.columns:
        pos = signal_positions(forecasts[name], threshold, variance=variance, vol_target=vol_target)
        bt = run_backtest(pos, realised, cost_bps)
        curves[name] = bt["equity"]
        rows.append({"strategy": name, **performance(bt["net"], bt["position"])})
    return pd.DataFrame(rows).set_index("strategy"), pd.DataFrame(curves)
