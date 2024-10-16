import pandas as pd
import pytest

from uber_forecast import pipeline
from uber_forecast.config import load_config
from uber_forecast.features import TARGET


@pytest.fixture
def tmp_cfg(tmp_path):
    return load_config(overrides={"output": {"figures": str(tmp_path / "fig"), "results": str(tmp_path / "res")},
                                  "tuning": {"enabled": False}})


def test_prepare_uses_bundled_data(tmp_cfg):
    art = pipeline.prepare(tmp_cfg)
    assert art.data[TARGET].notna().all()
    assert art.data.index.max() < pd.Timestamp(tmp_cfg["data"]["end"])


def test_forecast_and_backtest_end_to_end(tmp_cfg, tmp_path):
    art = pipeline.prepare(tmp_cfg)
    pipeline.run_forecasts(tmp_cfg, art, ["random_walk", "historical_mean", "ridge"])
    assert {"Random Walk", "Historical Mean", "Ridge"} <= set(art.forecasts.columns)
    assert (tmp_path / "res" / "forecast_metrics.csv").exists()
    summary = pipeline.run_backtest(tmp_cfg, art)
    assert "Buy & Hold" in summary.index
