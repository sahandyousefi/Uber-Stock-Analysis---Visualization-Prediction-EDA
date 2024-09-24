from __future__ import annotations

import argparse
import logging
import sys

from . import pipeline
from .config import load_config, resolve
from .data import download_prices
from .models import MODEL_NAMES


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uber-forecast", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="path to a YAML config")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("diagnostics", help="descriptive statistics, stationarity tests and EDA figures")

    for name in ("forecast", "run"):
        p = sub.add_parser(name, help="walk-forward model comparison" if name == "forecast" else "full pipeline")
        p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=None)
        p.add_argument("--no-tuning", action="store_true")

    dl = sub.add_parser("download", help="refresh raw prices from Yahoo Finance")
    dl.add_argument("--start", default=None)
    dl.add_argument("--end", default=None)
    return parser
