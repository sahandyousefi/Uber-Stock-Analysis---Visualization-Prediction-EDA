"""Feature engineering for next-day return forecasting.

Every feature on date t uses information available at the close of t only,
and the target on row t is the log return realised on the next trading day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "target"


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.where(loss != 0.0, 100.0).where(gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, signal line and histogram, scaled by price."""
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    out = pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})
    out = out.div(close, axis=0)
    out.iloc[: slow - 1] = np.nan
    return out


def bollinger_percent_b(close: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.Series:
    """Position of the close inside the Bollinger band (0 = lower, 1 = upper)."""
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    lower, upper = mid - n_std * std, mid + n_std * std
    return (close - lower) / (upper - lower)


def average_true_range(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average True Range with Wilder smoothing."""
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def rolling_beta(asset: pd.Series, bench: pd.Series, window: int = 63) -> pd.Series:
    """Rolling OLS beta of asset returns on benchmark returns."""
    cov = asset.rolling(window).cov(bench)
    var = bench.rolling(window).var()
    return cov / var


def parkinson_volatility(high: pd.Series, low: pd.Series, window: int = 21) -> pd.Series:
    """Range-based volatility estimator (daily units)."""
    hl = np.log(high / low) ** 2
    return np.sqrt(hl.rolling(window).mean() / (4.0 * np.log(2.0)))


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Cyclical encodings of day of week and month."""
    dow = index.dayofweek.to_numpy()
    month = index.month.to_numpy()
    return pd.DataFrame(
        {
            "dow_sin": np.sin(2 * np.pi * dow / 5),
            "dow_cos": np.cos(2 * np.pi * dow / 5),
            "month_sin": np.sin(2 * np.pi * (month - 1) / 12),
            "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
        },
        index=index,
    )


def build_features(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Build the feature matrix from an aligned price frame."""
    fcfg = cfg["features"]
    ret = frame["log_return"]
    bench = frame["bench_log_return"]
    close = frame["close"]
    feats: dict[str, pd.Series] = {}

    for lag in fcfg["return_lags"]:
        feats[f"ret_lag_{lag}"] = ret.shift(lag - 1)
        feats[f"bench_ret_lag_{lag}"] = bench.shift(lag - 1)

    for w in fcfg["windows"]:
        feats[f"ret_mean_{w}"] = ret.rolling(w).mean()
        feats[f"ret_std_{w}"] = ret.rolling(w).std()
        feats[f"bench_ret_mean_{w}"] = bench.rolling(w).mean()

    feats["ret_skew_63"] = ret.rolling(63).skew()
    feats["vol_ratio_5_63"] = feats["ret_std_5"] / feats["ret_std_63"]
    feats["parkinson_vol_21"] = parkinson_volatility(frame["high"], frame["low"], 21)

    for w in fcfg["sma_windows"]:
        feats[f"close_to_sma_{w}"] = close / close.rolling(w).mean() - 1.0

    feats["rsi_14"] = rsi(close, 14) / 100.0
    feats.update({k: v for k, v in macd(close).items()})
    feats["bb_percent_b"] = bollinger_percent_b(close)
    feats["atr_14_pct"] = average_true_range(frame["high"], frame["low"], close) / close

    feats["intraday_range"] = (frame["high"] - frame["low"]) / close
    feats["close_open_ret"] = np.log(close / frame["open"])
    feats["gap_ret"] = np.log(frame["open"] / close.shift(1))

    log_vol = np.log(frame["volume"].replace(0, np.nan))
    feats["volume_change"] = log_vol.diff()
    feats["volume_z_21"] = (log_vol - log_vol.rolling(21).mean()) / log_vol.rolling(21).std()

    feats["beta_qqq"] = rolling_beta(ret, bench, fcfg["beta_window"])
    feats["corr_qqq"] = ret.rolling(fcfg["beta_window"]).corr(bench)
    feats["excess_ret_21"] = (ret - feats["beta_qqq"] * bench).rolling(21).sum()

    out = pd.DataFrame(feats, index=frame.index)
    out = out.join(calendar_features(frame.index))
    return out.replace([np.inf, -np.inf], np.nan)


def make_supervised(frame: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Attach the next-day log return as target and drop incomplete rows."""
    data = features.copy()
    data[TARGET] = frame["log_return"].shift(-1)
    return data.dropna()


def feature_columns(data: pd.DataFrame) -> list[str]:
    return [c for c in data.columns if c != TARGET]
