"""Loading, validation and alignment of daily price data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve

OHLC = ["Open", "High", "Low", "Close"]
REQUIRED = OHLC + ["Volume"]


def validate_prices(df: pd.DataFrame) -> None:
    """Raise ValueError if the frame is not a clean daily OHLCV series."""
    missing = [col for col in REQUIRED if col not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("index must be sorted and unique")
    if df[REQUIRED].isna().any().any():
        raise ValueError("price data contains missing values")
    if (df[OHLC] <= 0).any().any():
        raise ValueError("prices must be strictly positive")
    if (df["Volume"] < 0).any():
        raise ValueError("volume cannot be negative")
    upper = df[["Open", "Close", "Low"]].max(axis=1)
    lower = df[["Open", "Close", "High"]].min(axis=1)
    broken = (df["High"] < upper) | (df["Low"] > lower)
    if broken.any():
        raise ValueError(f"{int(broken.sum())} rows violate OHLC consistency")


def load_prices(path: str | Path) -> pd.DataFrame:
    """Read a daily OHLCV CSV indexed by date."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").set_index("Date")
    df.index.name = "Date"
    validate_prices(df)
    return df


def download_prices(ticker: str, start: str, end: str, path: str | Path) -> pd.DataFrame:
    """Download daily prices from Yahoo Finance and store them in the raw format."""
    import yfinance as yf

    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.Ticker(ticker).history(start=start, end=end_exclusive, auto_adjust=False, actions=True)
    raw.index = raw.index.tz_localize(None).normalize()
    out = raw[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].copy()
    out["Dividends"] = raw.get("Dividends", 0.0)
    out = out.round({"Open": 2, "High": 2, "Low": 2, "Close": 2, "Adj Close": 4})
    out.index.name = "Date"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path)
    return out


def log_returns(close: pd.Series, dividends: pd.Series | None = None) -> pd.Series:
    """Daily log returns, including cash dividends when provided."""
    numerator = close if dividends is None else close + dividends.fillna(0.0)
    return np.log(numerator / close.shift(1)).rename("log_return")


def load_dataset(cfg: dict) -> pd.DataFrame:
    """Load the target stock and its benchmark on a common trading calendar."""
    raw_dir = resolve(cfg["data"]["raw_dir"])
    stock = load_prices(raw_dir / f"{cfg['data']['ticker']}.csv")
    bench = load_prices(raw_dir / f"{cfg['data']['benchmark']}.csv")

    start, end = cfg["data"]["start"], cfg["data"]["end"]
    stock = stock.loc[start:end]
    bench = bench.loc[start:end]

    frame = stock[REQUIRED].rename(columns=str.lower)
    frame["bench_close"] = bench["Close"]
    frame["bench_dividend"] = bench.get("Dividends", pd.Series(0.0, index=bench.index))
    frame = frame.dropna(subset=["bench_close"])

    frame["log_return"] = log_returns(frame["close"])
    frame["bench_log_return"] = log_returns(frame["bench_close"], frame["bench_dividend"])
    frame = frame.drop(columns="bench_dividend").iloc[1:]
    return frame


def split_by_date(frame: pd.DataFrame, test_start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split; rows on or after ``test_start`` go to the test set."""
    cut = pd.Timestamp(test_start)
    return frame.loc[frame.index < cut], frame.loc[frame.index >= cut]
