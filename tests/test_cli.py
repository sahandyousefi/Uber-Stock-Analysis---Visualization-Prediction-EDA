import pytest

from uber_forecast import cli


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        cli._parser().parse_args([])


def test_parser_accepts_model_subset():
    args = cli._parser().parse_args(["forecast", "--models", "random_walk", "arima", "--no-tuning"])
    assert args.command == "forecast"
    assert args.models == ["random_walk", "arima"]
    assert args.no_tuning


def test_parser_rejects_unknown_model():
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["forecast", "--models", "prophet"])
