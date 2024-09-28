import pytest

from uber_forecast import cli


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        cli._parser().parse_args([])
