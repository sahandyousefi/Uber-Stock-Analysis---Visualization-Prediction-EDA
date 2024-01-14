from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve

OHLC = ["Open", "High", "Low", "Close"]
REQUIRED = OHLC + ["Volume"]


def validate_prices(df: pd.DataFrame) -> None:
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
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").set_index("Date")
    df.index.name = "Date"
    validate_prices(df)
    return df
