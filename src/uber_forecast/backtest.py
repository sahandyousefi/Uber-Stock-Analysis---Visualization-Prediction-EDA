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
    pos = (forecast > threshold).astype(float)
    if allow_short:
        pos = pos - (forecast < -threshold).astype(float)
    if variance is not None and vol_target is not None:
        daily_target = vol_target / np.sqrt(PERIODS)
        scale = (daily_target / np.sqrt(variance.reindex(forecast.index))).clip(upper=1.0)
        pos = pos * scale.fillna(1.0)
    return pos.rename("position")


def run_backtest(positions: pd.Series, realised: pd.Series, cost_bps: float = 5.0) -> pd.DataFrame:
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
