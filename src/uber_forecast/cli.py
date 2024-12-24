"""Command line entry point.

Examples
--------
    uber-forecast run
    uber-forecast forecast --models random_walk arima lightgbm
    uber-forecast download --end 2024-06-28
"""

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


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    overrides = {"tuning": {"enabled": False}} if getattr(args, "no_tuning", False) else None
    cfg = load_config(args.config, overrides)

    if args.command == "download":
        start = args.start or cfg["data"]["start"]
        end = args.end or cfg["data"]["end"]
        for ticker in (cfg["data"]["ticker"], cfg["data"]["benchmark"]):
            path = resolve(cfg["data"]["raw_dir"]) / f"{ticker}.csv"
            download_prices(ticker, start, end, path)
            logging.info("saved %s", path)
        return 0

    art = pipeline.prepare(cfg)
    if args.command == "diagnostics":
        pipeline.run_diagnostics(cfg, art)
    elif args.command == "forecast":
        tuned = pipeline.tune(cfg, art)
        pipeline.run_forecasts(cfg, art, args.models, tuned)
        print(art.metrics.round(5).to_string())
    elif args.command == "run":
        pipeline.run_diagnostics(cfg, art)
        tuned = pipeline.tune(cfg, art)
        pipeline.run_forecasts(cfg, art, args.models, tuned)
        pipeline.run_volatility(cfg, art)
        summary = pipeline.run_backtest(cfg, art)
        print(art.metrics.round(5).to_string())
        print()
        print(summary.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
