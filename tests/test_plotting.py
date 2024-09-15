import numpy as np
import pandas as pd

from uber_forecast import plotting


def test_eda_figures_are_written(tmp_path, frame):
    plotting.set_style()
    paths = [
        plotting.price_overview(frame, tmp_path / "price.png"),
        plotting.return_distribution(frame["log_return"], tmp_path / "dist.png"),
        plotting.rolling_risk(frame, tmp_path / "risk.png"),
        plotting.acf_pacf(frame["log_return"], tmp_path / "acf.png", lags=10),
    ]
    for path in paths:
        assert path.exists() and path.stat().st_size > 0
