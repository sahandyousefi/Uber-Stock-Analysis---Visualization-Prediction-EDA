import pandas as pd
import pytest

from uber_forecast import pipeline
from uber_forecast.config import load_config
from uber_forecast.features import TARGET


@pytest.fixture
def tmp_cfg(tmp_path):
    return load_config(overrides={"output": {"figures": str(tmp_path / "fig"), "results": str(tmp_path / "res")},
                                  "tuning": {"enabled": False}})
